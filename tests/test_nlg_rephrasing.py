"""验证 NLG 确实调用模型，并保留按钮、业务数据及持久化历史。"""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import yaml

from wj_ai.agent.actions import ActionResult, get_action
from wj_ai.agent.agent import Agent, AgentConfig
from wj_ai.core.domain import Domain
from wj_ai.core.stores import create_tracker_store
from wj_ai.core.tracker import DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.flow import Flow, FlowsList
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.nlg.nlg_generator import NLGResponse
from wj_ai.nlg.response_rephraser import RephraserConfig, ResponseRephraser
from wj_ai.nlg.template_nlg import TemplateNLG
from wj_ai.policies.flow_policy import FlowPolicy
from wj_ai.policies.policy_ensemble import PolicyEnsemble
from wj_ai.shared.llm.base_client import LLMClient, LLMResponse


ORIGINAL = "请选择需要办理的售后类型：退款、退货或换货。"
REPHRASED = "您好，请选择您需要办理的售后类型：退款、退货或换货。"
BUTTONS = [{"title": "换货", "payload": "/SetSlots(answer=换货)"}]


def make_client(content=REPHRASED):
    client = AsyncMock(spec=LLMClient)
    client.complete.return_value = LLMResponse(content=content)
    return client


class ResponseRephraserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = make_client()
        self.rephraser = ResponseRephraser(llm_client=self.client)
        self.tracker = DialogueStateTracker(sender_id="nlg-unit")
        self.tracker.update_with_message(UserMessage(text="我要申请换货"))

    async def test_only_text_changes_and_original_response_is_not_mutated(self):
        response = {
            "text": ORIGINAL, "buttons": deepcopy(BUTTONS), "image": "test.png",
            "custom": {"layout": "card"}, "channel_data": {"key": "value"},
            "metadata": {"source": "test-action"},
        }
        original = deepcopy(response)
        result = await self.rephraser.rephrase_response(response, self.tracker)
        self.client.complete.assert_awaited_once()
        self.assertEqual(result["text"], REPHRASED)
        for key in ("buttons", "image", "custom", "channel_data"):
            self.assertEqual(result[key], original[key])
        self.assertEqual(result["metadata"], {
            "source": "test-action", "rephrased": True, "original_text": ORIGINAL,
        })
        self.assertEqual(response, original)

    async def test_short_empty_disabled_and_opted_out_responses_do_not_call_model(self):
        for response in (
            {"text": "请选择订单"}, {"text": ""}, {"image": "test.png"},
            {"text": ORIGINAL, "metadata": {"rephrase": False}},
            {"text": ORIGINAL, "metadata": {"rephrased": True}},
        ):
            with self.subTest(response=response):
                self.assertEqual(await self.rephraser.rephrase_response(response), response)
        self.rephraser.rephrase_config.enabled = False
        response = {"text": ORIGINAL}
        self.assertEqual(await self.rephraser.rephrase_response(response), response)
        self.client.complete.assert_not_awaited()

    async def test_explicit_rephrase_overrides_length_threshold(self):
        self.client.complete.return_value = LLMResponse(content="您好，请选择订单。")
        result = await self.rephraser.rephrase_response({"text": "请选择订单", "metadata": {"rephrase": True}})
        self.assertEqual(result["text"], "您好，请选择订单。")
        self.client.complete.assert_awaited_once()

    async def test_model_error_falls_back_without_rephrased_marker(self):
        self.client.complete.side_effect = TimeoutError("test timeout")
        response = {"text": ORIGINAL, "buttons": deepcopy(BUTTONS)}
        with self.assertLogs("wj_ai.nlg.response_rephraser", level="ERROR"):
            result = await self.rephraser.rephrase_response(response, self.tracker)
        self.assertEqual(result, response)
        self.assertNotIn("metadata", result)

    async def test_changed_amount_identifier_or_placeholder_is_rejected(self):
        pairs = (
            ("订单 ord_demo_1001_04 退款金额为99.00元。", "您好，订单 ord_demo_1001_04 退款金额为199.00元。"),
            ("订单 ord_demo_1001_04 符合售后条件。", "您好，订单 bad_demo_1001_04 符合售后条件。"),
            ("您好，订单 {order_id} 的售后申请已提交。", "您好，这笔订单的售后申请已提交。"),
        )
        for original, rewritten in pairs:
            with self.subTest(original=original):
                self.client.complete.return_value = LLMResponse(content=rewritten)
                with self.assertLogs("wj_ai.nlg.response_rephraser", level="WARNING"):
                    result = await self.rephraser.rephrase_response({"text": original})
                self.assertEqual(result, {"text": original})

    async def test_decorator_mode_reads_user_message_object_and_keeps_buttons(self):
        self.rephraser.base_generator = SimpleNamespace(generate=AsyncMock(return_value=NLGResponse(
            text=ORIGINAL, buttons=deepcopy(BUTTONS), metadata={"source": "template"},
        )))
        context = self.rephraser._build_context(self.tracker)
        self.assertEqual(context["last_user_message"], "我要申请换货")
        result = await self.rephraser.generate("utter_ask_answer", self.tracker)
        self.assertEqual(result.text, REPHRASED)
        self.assertEqual(result.buttons, BUTTONS)
        self.assertTrue(result.metadata["rephrased"])
        self.client.complete.assert_awaited_once()


class AgentNLGTests(unittest.IsolatedAsyncioTestCase):
    async def test_loading_project_initializes_configured_rephraser(self):
        client = make_client()
        with TemporaryDirectory(prefix="wj-nlg-test-") as directory:
            project = Path(directory)
            files = {
                "domain.yml": {"responses": {"utter_greet": [{"text": ORIGINAL}]}},
                "flows.yml": {"flows": {"greet": {"steps": [{"action": "utter_greet"}]}}},
                "config.yml": {"pipeline": [{"name": "LLMCommandGenerator", "llm": "default"}]},
                "endpoints.yml": {
                    "tracker_store": {"type": "memory"},
                    "models": {"default": {"type": "qwen", "model": "test-model", "api_key": "test-key"}},
                    "nlg": {"rephrase": {"enabled": True, "model": "default", "style": "friendly"}},
                },
            }
            for name, contents in files.items():
                (project / name).write_text(yaml.safe_dump(contents, allow_unicode=True), encoding="utf-8")
            with patch.object(sys, "path", sys.path.copy()):
                with patch("wj_ai.shared.llm.create_llm_client", return_value=client):
                    agent = Agent.load(project, config=AgentConfig(flows_path="flows.yml"))
            try:
                self.assertIsInstance(agent.nlg_generator, ResponseRephraser)
                self.assertIsInstance(agent.nlg_generator.base_generator, TemplateNLG)
                self.assertEqual(agent.nlg_generator.rephrase_config.llm_model, "test-model")
                tracker = DialogueStateTracker(sender_id="nlg-loaded-project")
                tracker.update_with_message(UserMessage(text="你好"))
                result = await agent.nlg_generator.generate("utter_greet", tracker, agent.domain)
                self.assertEqual(result.text, REPHRASED)
            finally:
                await agent.close()

    def make_agent(self, nlg, *, custom=False):
        domain = Domain.from_dict({
            "slots": {"answer": {"type": "text"}},
            "responses": {"utter_ask_answer": [{"text": ORIGINAL, "buttons": deepcopy(BUTTONS)}]},
        })
        steps = [{"action": "action_nlg_test"}] if custom else [{"collect": "answer"}]
        flows = FlowsList([Flow.from_dict("nlg_test", {"steps": steps})])
        store = create_tracker_store("memory")
        command_client = make_client("start flow nlg_test")
        agent = Agent(
            domain=domain, flows=flows, tracker_store=store,
            command_generator=LLMCommandGenerator(llm_client=command_client),
            policy_ensemble=PolicyEnsemble([FlowPolicy(flows=flows)]),
            nlg_generator=nlg,
        )
        self.addAsyncCleanup(agent.close)
        return agent

    async def test_agent_sends_rephrased_template_and_saves_identical_history(self):
        client = make_client()
        agent = self.make_agent(ResponseRephraser(llm_client=client))
        response = await agent.handle_message("我要申请售后", sender_id="nlg-history")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(response.messages[0]["text"], REPHRASED)
        self.assertEqual(response.messages[0]["buttons"], BUTTONS)
        client.complete.assert_awaited_once()
        tracker = await agent.get_tracker("nlg-history")
        saved = tracker.to_dict()["dialogue_turns"][-1]["bot_messages"][-1]
        self.assertEqual(saved["text"], REPHRASED)
        self.assertEqual(saved["data"], response.messages[0])
        await agent.handle_message(BUTTONS[0]["payload"], sender_id="nlg-history")
        tracker = await agent.get_tracker("nlg-history")
        self.assertIsNone(tracker.active_flow)
        client.complete.assert_awaited_once()

    async def test_custom_action_is_rephrased_without_rerunning_business_action(self):
        client = make_client()
        agent = self.make_agent(ResponseRephraser(llm_client=client), custom=True)
        action = SimpleNamespace(run=AsyncMock(return_value=ActionResult(responses=[{
            "text": ORIGINAL, "buttons": deepcopy(BUTTONS),
        }])))
        with patch("wj_ai.agent.graph.nodes.action.get_action", side_effect=lambda name: (
            action if name == "action_nlg_test" else get_action(name)
        )):
            response = await agent.handle_message("测试自定义回复")
        self.assertEqual(response.messages[0]["text"], REPHRASED)
        self.assertEqual(response.messages[0]["buttons"], BUTTONS)
        action.run.assert_awaited_once()
        client.complete.assert_awaited_once()

    async def test_unexpected_nlg_error_cannot_fail_successful_action(self):
        nlg = SimpleNamespace(rephrase_response=AsyncMock(side_effect=RuntimeError("test failure")))
        agent = self.make_agent(nlg)
        with self.assertLogs("wj_ai.agent.graph.nodes.action", level="WARNING"):
            response = await agent.handle_message("我要申请售后")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(response.messages, [{
            "text": ORIGINAL, "buttons": BUTTONS, "image": None, "custom": None,
        }])

    async def test_missing_or_disabled_nlg_keeps_original_response(self):
        client = make_client()
        for nlg in (None, ResponseRephraser(config=RephraserConfig(enabled=False), llm_client=client)):
            with self.subTest(nlg=nlg):
                agent = self.make_agent(nlg)
                response = await agent.handle_message("我要申请售后")
                self.assertEqual(response.messages, [{
                    "text": ORIGINAL, "buttons": BUTTONS, "image": None, "custom": None,
                }])
        client.complete.assert_not_awaited()

    async def test_shared_graph_does_not_mix_agent_rephrasers(self):
        clients = [make_client(REPHRASED), make_client("请告诉我您需要退款、退货还是换货。")]
        agents = [self.make_agent(ResponseRephraser(llm_client=client)) for client in clients]
        self.assertIs(agents[0].graph, agents[1].graph)
        for agent, client in zip(agents, clients):
            response = await agent.handle_message("我要申请售后")
            self.assertEqual(response.messages[0]["text"], client.complete.return_value.content)
            client.complete.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
