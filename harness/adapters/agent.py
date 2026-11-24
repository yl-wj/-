"""Run real Agent.handle_message and instrument the existing component interfaces."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import httpx

import ecs_demo.actions as demo_actions
from harness.adapters.llm import BudgetExceeded, ObservedLLM
from harness.adapters.sandbox import Sandbox, SyntheticRetriever, database_diff
from harness.context import ROOT
from harness.trace import Trace, command_signature, jsonable, snapshot
from wj_ai.agent.agent import Agent
from wj_ai.agent.actions import get_action
from wj_ai.core.domain import Domain
from wj_ai.core.stores.json_store import JsonTrackerStore
from wj_ai.core.tracker import BotMessage, UserMessage
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator, LLMGeneratorConfig
from wj_ai.nlg.response_rephraser import RephraserConfig, ResponseRephraser
from wj_ai.policies.enterprise_search_policy import EnterpriseSearchPolicy
from wj_ai.policies.flow_policy import FlowPolicy
from wj_ai.policies.policy_ensemble import PolicyEnsemble


class AgentAdapter:
    def __init__(self, inputs, fixture_file, client, model_config, run_budget, role_clients=None):
        # Accept the runtime projection, not a Task object; labels stay in the runner.
        from harness.tasks import TaskInput
        if not isinstance(inputs, TaskInput):
            raise TypeError("AgentAdapter only accepts TaskInput")
        self.inputs, self.fixture_file = inputs, fixture_file
        self.client, self.model_config, self.run_budget = client, model_config, run_budget
        self.role_clients = role_clients
        self.trace = Trace(inputs.budgets, inputs.fixture.faults)
        self.identities = {}
        self.last_responses = {}
        self.seeded = set()
        self.http_clients = {}
    #根据组件角色返回对应的LLM客户端，用于调用大模型，看是调本地微调模型还是调用通用大模型
    def llm(self, role):
        role_config = self.model_config.for_role(role)
        client = (self.role_clients or {}).get(role, self.client)
        return ObservedLLM(client, role_config, self.run_budget, self.trace, role)
    #给LLMCommandGenerator添加自定义的generate方法，用于记录命令生成过程,不污染原始方法
    def observe_generator(self, generator):
        #generator是LLMCommandGenerator的实例，用于生成命令
        original = generator.generate
        async def generate(tracker, domain=None, flows=None):
            #创建一个追踪事件（event），用于记录系统中某个组件的执行过程。
            e = self.trace.start("command_slots", "generation", {"tracker": snapshot(tracker)})
            try:
                result = await original(tracker, domain, flows)
                self.trace.finish(e, {"raw_output": result.raw_output,
                                      "commands": [command_signature(c) for c in result.commands],
                                      "parse_errors": result.metadata.get("parse_errors", []),
                                      "error": result.metadata.get("error")})
                return result
            except BaseException as exc:
                self.trace.finish(e, error=str(exc))
                raise
        generator.generate = generate

    def observe_processor(self):
        original = self.agent.command_processor.process
        def process(commands, tracker):
            e = self.trace.start("command_slots", "processor", {
                "commands": [command_signature(c) for c in commands], "before": snapshot(tracker)})
            try:
                result = original(commands, tracker)
                self.trace.finish(e, {"result": jsonable(result), "tracker": snapshot(tracker)})
                return result
            except BaseException as exc:
                self.trace.finish(e, error=str(exc))
                raise
        self.agent.command_processor.process = process

    def observe_policy(self):
        original = self.agent.policy_ensemble.predict
        async def predict(tracker, *args, **kwargs):
            e = self.trace.start("flow_policy", "policy", {"before": snapshot(tracker)})
            try:
                result = await original(tracker, *args, **kwargs)
                self.trace.finish(e, {"prediction": jsonable(result), "tracker": snapshot(tracker)})
                return result
            except BaseException as exc:
                self.trace.finish(e, error=str(exc))
                raise
        self.agent.policy_ensemble.predict = predict

    def observed_action(self, name):
        action = self.custom_actions.get(name) or get_action(name)
        if action is None:
            e = self.trace.start("tool_action", "action", {"name": name})
            self.trace.finish(e, error="ActionNotFound")
            return None
        adapter = self
        class ObservedAction:
            async def run(self, tracker, domain=None, **kwargs):
                e = adapter.trace.start("tool_action", "action", {"name": name, "before": snapshot(tracker)})
                try:
                    result = await action.run(tracker, domain, **kwargs)
                    adapter.trace.finish(e, {"success": result.success, "responses": result.responses,
                                             "tracker": snapshot(tracker)})
                    return result
                except BaseException as exc:
                    adapter.trace.finish(e, error=str(exc))
                    raise
        return ObservedAction()

    def create_store(self, path):
        store = JsonTrackerStore(domain=self.domain, path=str(path))
        original = store.save
        async def save(tracker):
            e = self.trace.start("transaction_persistence", "tracker_save", {"sender": tracker.sender_id})
            try:
                if self.trace.fault("storage"):
                    raise RuntimeError("InjectedStorageUnavailable")
                await original(tracker)
                self.trace.finish(e, {"saved": True})
            except BaseException as exc:
                self.trace.finish(e, error=str(exc))
                raise
        store.save = save
        return store

    async def setup_http(self):
        from wj_ai.api.auth import AuthService
        from wj_ai.api.server import WJServer
        self.auth = AuthService(self.sandbox.sessions)
        self.auth.initialize()
        self.server = WJServer(agent=self.agent, auth_service=self.auth)

    async def http_client(self, session, identity):
        if session not in self.http_clients:
            client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.server.app), base_url="http://harness.local")
            self.http_clients[session] = client
            await self.login(client, identity)
        return self.http_clients[session]

    async def login(self, client, identity):
        name = "root" if identity.role == "admin" else identity.user_id
        result = await client.post("/api/auth/login", json={"username": name, "password": name})
        if result.status_code != 200:
            raise RuntimeError("SyntheticLoginFailed")

    async def get_tracker(self, session, identity, seed=True):
        sender = f"user-{identity.user_id}-{session}"
        if self.inputs.transport == "http":
            from wj_ai.api.auth import COOKIE_NAME
            client = self.http_clients.get(session)
            try:
                auth = self.auth.identity(client.cookies.get(COOKIE_NAME))
                sender = auth.tracker_id(session)
                identity = identity.model_copy(update={"user_id": auth.effective_user_id})
            except Exception:
                return None, None
        tracker = await self.agent.tracker_store.get_or_create_tracker(sender)
        tracker.bind_user(identity.user_id)
        if seed and sender not in self.seeded:
            state = self.inputs.initial_state
            for key, value in state.slots.items():
                if key not in self.domain.slots:
                    raise ValueError(f"Unknown fixture slot: {key}")
                tracker.set_slot(key, value)
            if state.flow:
                tracker.start_flow(state.flow, state.step)
                tracker.dialogue_stack.top_flow_frame().slot_to_collect = state.collecting
            for message in state.history:
                if message["role"] == "user":
                    tracker.update_with_message(UserMessage(text=message["content"], sender_id=sender))
                else:
                    tracker.add_bot_message(BotMessage(text=message["content"]))
            self.seeded.add(sender)
            await self.agent.tracker_store.save(tracker)
        return tracker, sender
#执行单个测试轮次（turn）的核心驱动函数。它在 AgentAdapter.run 的循环中被逐轮调用，
# 负责把这一轮的输入（发消息、点按钮、登录切换或模拟重启等）交给真实客服系统执行，
# 并自动记录执行前后的会话状态与数据库变化，供后续评分器做断言。
    async def execute_turn(self, turn):
        identity = turn.identity or self.identities.get(turn.session, self.inputs.identity)
        self.identities.setdefault(turn.session, identity)
        if self.inputs.transport == "http":
            await self.http_client(turn.session, identity)
        tracker, sender = await self.get_tracker(turn.session, identity)
        before = snapshot(tracker)
        prior_db = self.sandbox.snapshot()
        transport = {}
        responses = []
        e = self.trace.start("input_identity", "turn", {"session": turn.session, "identity": identity.model_dump(),
                                                       "operation": turn.operation, "text": turn.text, "button": turn.button})
        try:
            if turn.operation == "reload":
                await self.agent.flush_pending_saves()
                self.agent.tracker_store = self.create_store(self.store_path)
            elif turn.operation == "restart":
                await self.agent.reset_tracker(sender, user_id=identity.user_id)
            elif turn.operation in ("logout", "login", "switch_user"):
                if self.inputs.transport != "http":
                    raise ValueError("authentication operations require the actual HTTP boundary")
                client = self.http_clients[turn.session]
                if turn.operation == "logout":
                    result = await client.post("/api/auth/logout")
                elif turn.operation == "login":
                    name = "root" if identity.role == "admin" else identity.user_id
                    result = await client.post("/api/auth/login", json={"username": name, "password": name})
                    if result.status_code == 200:
                        self.identities[turn.session] = identity
                else:
                    result = await client.post("/api/auth/context", json={"user_id": identity.user_id})
                transport = {"status": result.status_code}
            else:
                text = turn.text
                if turn.button:
                    buttons = [b for r in self.last_responses.get(turn.session, []) for b in r.get("buttons", []) or []]
                    found = [b for b in buttons if b.get("title") == turn.button]
                    if len(found) != 1:
                        raise LookupError(f"ButtonNotFoundOrAmbiguous: {turn.button}")
                    text = found[0]["payload"]
                if self.inputs.mode == "command":
                    tracker.update_with_message(UserMessage(text=text, sender_id=sender))
                    result = await self.generator.generate(tracker, self.domain, self.flows.flows)
                    self.agent.command_processor.process(result.commands, tracker)
                    await self.agent.tracker_store.save(tracker)
                elif self.inputs.transport == "http":
                    result = await self.http_clients[turn.session].post("/api/messages", json={
                        "sender": turn.session, "message": text, "metadata": turn.metadata})
                    transport = {"status": result.status_code}
                    if result.status_code == 200:
                        responses = result.json()
                else:
                    async def main_message():
                        return await self.agent.handle_message(text, sender_id=sender,
                            metadata={**turn.metadata, "_auth": {"effective_user_id": identity.user_id}})
                    if turn.peers:
                        results = await asyncio.gather(main_message(), *(self.execute_peer(peer) for peer in turn.peers))
                        result, peer_results = results[0], results[1:]
                    else:
                        result, peer_results = await main_message(), []
                    responses = result.messages
                    transport = jsonable(result.metadata)
                    if peer_results:
                        transport["peers"] = {peer.session: value for peer, value in zip(turn.peers, peer_results)}
                self.last_responses[turn.session] = responses
            await self.agent.flush_pending_saves()
            tracker, _ = await self.get_tracker(turn.session, self.identities[turn.session], seed=False)
            self.trace.finish(e, {"tracker": snapshot(tracker)})
        except BaseException as exc:
            self.trace.finish(e, error=type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            after_db = self.sandbox.snapshot()
            self.trace.turns.append({"turn": self.trace.turn, "session": turn.session,
                "identity": identity.model_dump(), "before": before, "tracker": snapshot(tracker),
                "db_before": prior_db, "db": after_db, "db_diff": database_diff(prior_db, after_db),
                "responses": deepcopy(responses), "text": "\n".join(r.get("text") or "" for r in responses),
                "transport": transport})
            self.trace.emit()
#用来在同一个测试轮次里并发模拟“另一个同时在线用户（peer）”发消息的，核心目的是测试多用户并发访问同一个 Agent 时，
    # 会话状态、槽位和订单数据会不会串台（会话隔离）。
    async def execute_peer(self, peer):
        self.identities[peer.session] = peer.identity
        _, sender = await self.get_tracker(peer.session, peer.identity)
        result = await self.agent.handle_message(peer.text, sender_id=sender,
            metadata={"_auth": {"effective_user_id": peer.identity.user_id}})
        await self.agent._flush_pending_save(sender)
        tracker = await self.agent.get_tracker(sender)
        self.last_responses[peer.session] = result.messages
        return {"tracker": snapshot(tracker), "responses": result.messages,
                "text": "\n".join(m.get("text") or "" for m in result.messages)}
#agent在所有环境都准备好的情况下，真实的跑一次测试
    async def run(self):
        error = None
        #ExitStack 统一管理资源，函数结束时自动清理临时目录、沙箱和所有 monkey-patch。
        with ExitStack() as context:
            directory = context.enter_context(tempfile.TemporaryDirectory(prefix="harness-model-"))
            self.sandbox = context.enter_context(Sandbox(self.fixture_file, self.inputs.fixture, self.trace))
            from sqlalchemy.engine import Engine
            original_connect = Engine.connect
            def sqlite_only(engine, *args, **kwargs):
                if engine is not self.sandbox.engine:
                    e = self.trace.start("harness", "boundary_violation")
                    self.trace.finish(e, error="OnlyThisAttemptsSQLiteEngineIsAllowed")
                    raise RuntimeError("OnlyThisAttemptsSQLiteEngineIsAllowed")
                return original_connect(engine, *args, **kwargs)
            context.enter_context(patch.object(Engine, "connect", sqlite_only))
            self.store_path = Path(directory) / "trackers"
            self.domain = Domain.load(ROOT / "ecs_demo/domain")
            self.flows = FlowLoader().load(ROOT / "ecs_demo/data/flows")
            command_config = self.model_config.for_role("command")
            config = LLMGeneratorConfig(type=command_config.provider, model=command_config.model,
                temperature=command_config.temperature, max_tokens=command_config.max_tokens,
                timeout=command_config.timeout_seconds, enable_thinking=command_config.enable_thinking)
            self.generator = LLMCommandGenerator(config=config, llm_client=self.llm("command"))
            self.observe_generator(self.generator)
            retrieval = SyntheticRetriever(self.sandbox, self.llm("catalog"), self.trace)
            ensemble = PolicyEnsemble([FlowPolicy(flows=self.flows),
                EnterpriseSearchPolicy(llm_client=self.llm("answer"), retriever=retrieval)])
            nlg_config = self.model_config.for_role("nlg")
            nlg = ResponseRephraser(config=RephraserConfig(temperature=nlg_config.temperature),
                                    llm_client=self.llm("nlg")) if self.inputs.nlg else None
            if nlg:
                original_nlg = nlg.rephrase_response
                async def rephrase(response, tracker=None):
                    e = self.trace.start("response_nlg", "nlg", {"response": response})
                    result = await original_nlg(response, tracker)
                    self.trace.finish(e, result)
                    return result
                nlg.rephrase_response = rephrase
            self.agent = Agent(domain=self.domain, flows=self.flows, tracker_store=self.create_store(self.store_path),
                               command_generator=self.generator, policy_ensemble=ensemble, nlg_generator=nlg)
            self.observe_processor()
            self.observe_policy()
            self.custom_actions = {cls().name: cls() for name in demo_actions.__all__
                                   if (cls := getattr(demo_actions, name)).__name__.startswith("Action")}
            #在本次测评期间，临时把 action_node 里调用的 get_action 替换成 self.observed_action；等 run 执行完退出 with 块后，自动恢复原样。
            context.enter_context(patch("wj_ai.agent.graph.nodes.action.get_action", side_effect=self.observed_action))
            if self.inputs.transport == "http":
                await self.setup_http()
                #Sandbox.snapshot 按 {表名: {主键值: 行数据}} 的格式抓取下面 6 张会被业务读写的表
            initial_db = self.sandbox.snapshot()
            try:
                for number, turn in enumerate(self.inputs.turns, 1):
                    self.trace.turn = number
                    if number > self.inputs.budgets.max_turns:
                        raise BudgetExceeded("task_turn_budget")
                    self.run_budget.check()
                    # 把这一轮的数据状态准备好
                    self.sandbox.mutate(number)
                    #计算超时时间，确保每个 turn 都在预算内完成
                    remaining = self.trace.deadline - time.perf_counter()
                    if remaining <= 0:
                        raise BudgetExceeded("task_time_budget")
                    await asyncio.wait_for(self.execute_turn(turn), timeout=remaining)
                    self.run_budget.check()
            except Exception as exc:
                error = type(exc).__name__ + ": " + str(exc)
                e = self.trace.start("harness", "execution_error")
                self.trace.finish(e, error=error)
            finally:
                await self.agent.flush_pending_saves()
                for client in self.http_clients.values():
                    await client.aclose()
            result = self.trace.export()
            result.update(error=error, initial_db=initial_db, final_db=self.sandbox.snapshot())
            return result
