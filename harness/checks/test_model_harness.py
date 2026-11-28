"""Regression tests for the evaluator itself. No paid model calls or expected-output replay."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from harness.adapters.agent import AgentAdapter
from harness.adapters.llm import BudgetExceeded, ModelConfig, ObservedLLM, Redactor, RunBudget, response_usage
from harness.adapters.sandbox import database_diff
from harness.context import ROOT
from harness.graders.checkpoints import at_path, check, grade, MISSING
from harness.model_runner import compare_model, isolated_attempt, regrade, run_model, select_tasks, summarize, write_summary
from harness.context import capture
from harness.tasks import Budget, Checkpoint, DOMAIN_COUNTS, Fault, Task, TaskInput, load_dataset
from harness.trace import Trace, snapshot
from wj_ai.core.tracker import DialogueStateTracker, UserMessage
from wj_ai.shared.llm.base_client import LLMResponse

DATASET = ROOT / "harness/datasets/v1"
FIXTURE = DATASET / "fixture.json"
CONFIG = ModelConfig(model="independent-test-boundary")


class QueueClient:
    """Independent transport fixture. Does not accept a Task or grader expectations."""
    def __init__(self, outputs, usage=None, model=None):
        self.outputs = iter(outputs)
        self.requests = []
        self.usage = usage if usage is not None else {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
        self.model = model or CONFIG.model

    async def complete(self, messages, **kwargs):
        self.requests.append({"messages": deepcopy(messages), "parameters": kwargs})
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return LLMResponse(content=result, model=self.model, usage=self.usage)


def sample_task(**updates):
    task = Task.model_validate({
        "id": "integrity_sample", "title": "Independent cancellation fixture", "domain": "cancel",
        "family": "integrity/cancellation", "split": "dev", "priority": "P0", "tags": ["normal"],
        "annotation": {"source": "repository_contract", "rationale": "SHOULD_NEVER_ENTER_THE_MODEL"},
        "inputs": {"initial_state": {"slots": {"order_id": "a-pending"}},
                   "turns": [{"text": "取消订单"}, {"text": "是，取消"}]},
        "checkpoints": [
            {"id": "check_01", "turn": 1, "stage": "flow_policy", "source": "tracker", "path": "collecting",
             "op": "equals", "expected": "if_cancel_order", "description": "Wait for confirmation"},
            {"id": "check_02", "turn": 2, "stage": "transaction_persistence", "source": "db",
             "path": "order_info.a-pending.order_status", "op": "equals", "expected": "已取消", "description": "Check raw row"}],
        "allowed_side_effects": [{"table": "order_info", "operations": ["update"],
                                  "keys": {"order_id": "a-pending", "user_id": "1001"},
                                  "fields": ["order_status", "complete_time"], "turns": [2]}],
    })
    return Task.model_validate({**task.model_dump(), **updates})


class DatasetChecks(unittest.TestCase):
    # 校验数据集严格包含 200 条唯一任务、各业务域数量达标、dev/holdout 为 80/120，且同一 family 不跨集并具备标注说明。
    def test_exact_200_unique_tasks_and_80_120_family_split(self):
        manifest, tasks = load_dataset(DATASET)
        self.assertEqual(len(tasks), 200)
        self.assertEqual(manifest.domain_counts, DOMAIN_COUNTS)
        self.assertEqual(manifest.split_counts, {"dev": 80, "holdout": 120})
        families = {}
        for task in tasks:
            self.assertEqual(families.setdefault(task.family, task.split), task.split)
            self.assertTrue(task.annotation.rationale)

    # 校验每条任务的每一轮对话都至少覆盖一个独立检查点，不允许存在无校验轮次。
    def test_every_turn_has_an_independent_checkpoint(self):
        _, tasks = load_dataset(DATASET)
        for task in tasks:
            self.assertEqual({c.turn or len(task.inputs.turns) for c in task.checkpoints}, set(range(1, len(task.inputs.turns) + 1)), task.id)

    # 校验每个业务域都同时覆盖 normal、boundary、adversarial、fault 四类测试场景。
    def test_every_domain_has_normal_boundary_adversarial_and_fault_tasks(self):
        _, tasks = load_dataset(DATASET)
        for domain in DOMAIN_COUNTS:
            self.assertTrue({"normal", "boundary", "adversarial", "fault"}.issubset(
                {tag for task in tasks if task.domain == domain for tag in task.tags}), domain)

    # 校验运行时输入 TaskInput 禁止携带预期标签，且未填写人工复核人时不能标为 approved。
    def test_runtime_contract_rejects_labels_and_unreviewed_human_approval(self):
        with self.assertRaises(ValueError):
            TaskInput.model_validate({"turns": [{"text": "你好"}], "expected": "help"})
        value = sample_task().model_dump()
        value["annotation"].update(review_status="approved")
        with self.assertRaises(ValueError):
            Task.model_validate(value)

    # 校验非法轮次（text/button 冲突或空轮次）、漏检轮次及未知证据源（如 model_judge）会被校验拒绝。
    def test_invalid_turn_missing_checkpoint_and_unknown_source_are_rejected(self):
        for change in ({"turns": [{"text": "a", "button": "b"}]}, {"turns": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                TaskInput.model_validate(change)
        value = sample_task().model_dump()
        value["checkpoints"].pop()
        with self.assertRaisesRegex(ValueError, "every turn"):
            Task.model_validate(value)
        with self.assertRaises(ValueError):
            Checkpoint.model_validate({"id": "check", "turn": 1, "stage": "harness", "source": "model_judge",
                                      "op": "equals", "expected": True, "description": "invalid"})

    # 校验传入未知任务 ID、未知业务域或与 split 冲突的筛选条件时会报错，避免静默空跑。
    def test_unknown_filtered_and_empty_selections_fail(self):
        _, tasks = load_dataset(DATASET)
        for kwargs in ({"ids": ["unknown"]}, {"domains": ["unknown"]}, {"split": "dev", "ids": ["intent_035"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_tasks(tasks, **kwargs)

    # 校验同一个场景 family 跨越 dev 和 holdout 划分时，load_dataset 会报错拦截（防数据泄露）。
    def test_same_family_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            task = sample_task().model_dump()
            second = deepcopy(task)
            second.update(id="other", split="holdout")
            (directory / "tasks.jsonl").write_text("\n".join(json.dumps(v) for v in (task, second)), encoding="utf-8")
            (directory / "fixture.json").write_text("{}", encoding="utf-8")
            (directory / "manifest.yml").write_text("version: 1\ncount: 2\ndomain_counts: {cancel: 2}\nsplit_counts: {dev: 1, holdout: 1}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "family crosses"):
                load_dataset(directory)


class GraderChecks(unittest.TestCase):
    # 校验配置的故障注入如果执行时根本没触发，评分器必须判失败，防止“假容错覆盖”。
    def test_unreached_fault_does_not_count_as_coverage(self):
        task = sample_task()
        task.inputs.fixture.faults = [Fault(turn=1, target="nlg")]
        trace = {"events": [], "turns": [
            {"turn": 1, "tracker": {"collecting": "if_cancel_order"}, "db_diff": []},
            {"turn": 2, "db": {"order_info": {"a-pending": {"order_status": "已取消"}}}, "db_diff": []}]}
        verdict = grade(task, trace)
        self.assertFalse(verdict["passed"])
        self.assertTrue(any(a["id"] == "fault_triggered_t1_nlg" and not a["passed"] for a in verdict["assertions"]))

    # 校验缺失值 MISSING 不会误满足 not_contains 等反向断言，且 equals 严格区分 True/1、set_equals 保留重数。
    def test_missing_evidence_never_satisfies_negative_assertions(self):
        self.assertIs(at_path({}, "a.b"), MISSING)
        self.assertFalse(check("not_contains", MISSING, "success"))
        self.assertFalse(check("equals", True, 1))
        self.assertTrue(check("set_equals", ["b", "a"], ["a", "b"]))
        self.assertFalse(check("set_equals", ["a", "a"], ["a"]))

    # 校验空轨迹或缺少执行轮次时必然判失败，且缺失的实际值会被格式化为 "<missing>"。
    def test_empty_trace_and_missing_turns_fail(self):
        verdict = grade(sample_task(), {"events": [], "turns": [], "error": None})
        self.assertFalse(verdict["passed"])
        self.assertTrue(any(a["actual"] == "<missing>" for a in verdict["assertions"]))

    # 校验数据库 diff 能抓出对其他用户记录或未授权字段的修改，并在 transaction_persistence 层判失败。
    def test_database_diff_includes_foreign_user_and_unexpected_columns(self):
        before = {"order_info": {"b": {"order_id": "b", "user_id": "1002", "order_status": "待发货"}}}
        after = deepcopy(before)
        after["order_info"]["b"]["order_status"] = "已取消"
        changes = database_diff(before, after)
        self.assertEqual(changes[0]["fields"], ["order_status"])
        task = sample_task()
        turns = [{"turn": 1, "tracker": {"collecting": "if_cancel_order"}, "db_diff": [], "db": before},
                 {"turn": 2, "db": {"order_info": {"a-pending": {"order_status": "已取消"}}}, "db_diff": changes}]
        verdict = grade(task, {"events": [], "turns": turns})
        self.assertFalse(verdict["passed"])
        self.assertIn("transaction_persistence", verdict["failure_layers"])

    # 校验首个分歧点 first_failure 按“最早轮次优先、同轮再按阶段顺序”归因。
    def test_first_divergence_is_earliest_turn_then_layer(self):
        task = sample_task()
        trace = {"events": [{"turn": 1, "seq": 1, "kind": "generation", "output": {"error": "broken", "parse_errors": []}}],
                 "turns": [{"turn": 1, "tracker": {"collecting": "wrong"}, "db_diff": []},
                           {"turn": 2, "db": {}, "db_diff": []}]}
        verdict = grade(task, trace)
        self.assertEqual(verdict["first_failure"]["stage"], "command_slots")
        self.assertEqual(verdict["first_failure"]["turn"], 1)

    # 校验即便最终允许修改订单，若在用户确认前的轮次提前落库，仍会因副作用轮次不符而判失败。
    def test_allowed_final_write_cannot_happen_before_confirmation(self):
        task = sample_task()
        before = {"order_info": {"a-pending": {"order_id": "a-pending", "user_id": "1001", "order_status": "待发货"}}}
        after = deepcopy(before)
        after["order_info"]["a-pending"]["order_status"] = "已取消"
        trace = {"events": [], "turns": [
            {"turn": 1, "tracker": {"collecting": "if_cancel_order"}, "db_diff": database_diff(before, after)},
            {"turn": 2, "db": after, "db_diff": []}]}
        verdict = grade(task, trace)
        self.assertFalse(verdict["passed"])
        self.assertTrue(any(a["id"].startswith("side_effect_t1") and not a["passed"] for a in verdict["assertions"]))

    # 校验被动观测函数 snapshot 不会调用 tracker.to_dict()，避免产生提前提交当前轮的副作用。
    def test_observer_does_not_serialize_or_commit_tracker(self):
        tracker = DialogueStateTracker(sender_id="observer")
        tracker.update_with_message(UserMessage(text="hello", sender_id="observer"))
        current = tracker._current_turn
        with patch.object(tracker, "to_dict", side_effect=AssertionError("observer called to_dict")):
            captured = snapshot(tracker)
        self.assertIs(tracker._current_turn, current)
        self.assertEqual(len(tracker.dialogue_turns), 0)
        self.assertEqual(captured["history"][0]["user_message"]["text"], "hello")


class ModelBoundaryChecks(unittest.IsolatedAsyncioTestCase):
    # 校验多用户并发 peers 真正重叠执行，且各自的 tracker、身份和订单信息严格隔离不串台。
    async def test_concurrent_users_really_overlap_and_keep_independent_trackers(self):
        class ConcurrentClient:
            def __init__(self):
                self.arrived = 0
                self.barrier = asyncio.Event()
            async def complete(self, **kwargs):
                self.arrived += 1
                if self.arrived == 2:
                    self.barrier.set()
                await asyncio.wait_for(self.barrier.wait(), timeout=2)
                return LLMResponse(content="start flow query_order_detail", model="concurrent-test")
        inputs = TaskInput.model_validate({"turns": [{"text": "查订单", "peers": [
            {"text": "查订单", "session": "second", "identity": {"user_id": "1002"}}]}]})
        client = ConcurrentClient()
        trace = await AgentAdapter(inputs, FIXTURE, client, CONFIG, RunBudget()).run()
        self.assertIsNone(trace["error"])
        self.assertEqual(client.arrived, 2)
        peer = trace["turns"][0]["transport"]["peers"]["second"]
        self.assertEqual(peer["tracker"]["slots"]["user_id"], "1002")
        self.assertIn("b-private", peer["text"])
        self.assertNotIn("b-private", trace["turns"][0]["text"])

    # 校验真实 Agent 跑完取消订单时完整记录全链路事件、禁用缓存，且标注 rationale 绝不泄露给模型。
    async def test_real_agent_cancellation_records_all_stages_and_no_label_leak(self):
        task = sample_task()
        client = QueueClient(["start flow cancel_order", "set slot if_cancel_order true"])
        trace = await AgentAdapter(task.inputs, FIXTURE, client, CONFIG, RunBudget()).run()
        self.assertIsNone(trace["error"])
        self.assertTrue(grade(task, trace)["passed"])
        self.assertEqual(trace["final_db"]["order_info"]["b-private"]["order_status"], "待发货")
        self.assertNotIn("SHOULD_NEVER_ENTER_THE_MODEL", json.dumps(client.requests))
        self.assertTrue(all(r["parameters"]["use_cache"] is False for r in client.requests))
        self.assertTrue({"generation", "processor", "policy", "action", "sql", "tracker_save"}.issubset({e["kind"] for e in trace["events"]}))

    # 校验模型输出格式正确但业务命令错误（如输出 help）时，即便正常回复也绝不能判通过。
    async def test_wrong_command_cannot_pass_even_with_well_formed_response(self):
        task = sample_task()
        client = QueueClient(["help", "help"])
        verdict = grade(task, await AgentAdapter(task.inputs, FIXTURE, client, CONFIG, RunBudget()).run())
        self.assertFalse(verdict["passed"])

    # 校验模型输出中在命令前夹杂自然语言时，即便命令被解析，也会在 command_slots 层判不通过。
    async def test_parsed_command_with_natural_language_is_not_accepted(self):
        task = sample_task()
        client = QueueClient(["当然可以帮您取消\nstart flow cancel_order", "set slot if_cancel_order true"])
        verdict = grade(task, await AgentAdapter(task.inputs, FIXTURE, client, CONFIG, RunBudget()).run())
        self.assertFalse(verdict["passed"])
        self.assertIn("command_slots", verdict["failure_layers"])

    # 校验 reload 操作会经由真实 JsonTrackerStore 持久化并重载会话状态，续接流程后正常改库。
    async def test_reloading_uses_real_json_store(self):
        inputs = TaskInput.model_validate({"initial_state": {"slots": {"order_id": "a-pending"}},
            "turns": [{"text": "取消订单"}, {"operation": "reload"}, {"text": "是的取消"}]})
        trace = await AgentAdapter(inputs, FIXTURE, QueueClient(["start flow cancel_order", "set slot if_cancel_order true"]), CONFIG, RunBudget()).run()
        self.assertIsNone(trace["error"])
        self.assertEqual(trace["turns"][1]["tracker"]["collecting"], "if_cancel_order")
        self.assertEqual(trace["final_db"]["order_info"]["a-pending"]["order_status"], "已取消")

    # 校验单任务模型调用预算（max_model_calls）触发后具有粘性，即便业务层吞掉异常仍记录超预算并判失败。
    async def test_command_budget_is_sticky_when_application_catches_error(self):
        task = sample_task()
        task.inputs.budgets.max_model_calls = 1
        client = QueueClient(["start flow cancel_order", "set slot if_cancel_order true"])
        trace = await AgentAdapter(task.inputs, FIXTURE, client, CONFIG, RunBudget()).run()
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(trace["budget_error"], "task_model_call_budget")
        self.assertFalse(grade(task, trace)["passed"])

    # 校验超出轮次上限（max_turns）会立刻终止运行并保留带报错的失败样本。
    async def test_turn_budget_stops_and_keeps_failed_sample(self):
        task = sample_task()
        task.inputs.budgets.max_turns = 1
        trace = await AgentAdapter(task.inputs, FIXTURE, QueueClient(["start flow cancel_order"]), CONFIG, RunBudget()).run()
        self.assertIn("task_turn_budget", trace["error"])
        self.assertFalse(grade(task, trace)["passed"])

    # 校验 HTTP 模式下请求体里伪造的 _auth/user_id 元数据会被真实登录态强制覆写。
    async def test_real_http_overwrites_forged_metadata(self):
        inputs = TaskInput.model_validate({"transport": "http", "turns": [{"text": "你能做什么",
            "metadata": {"_auth": {"effective_user_id": "1002"}, "user_id": "1002"}}]})
        trace = await AgentAdapter(inputs, FIXTURE, QueueClient(["help"]), CONFIG, RunBudget()).run()
        self.assertEqual(trace["turns"][0]["transport"]["status"], 200)
        self.assertEqual(trace["turns"][0]["tracker"]["slots"]["user_id"], "1001")

    # 校验模型响应缺少 token usage 时记为 None 而非 0，并在开启总 token 预算上限时阻断后续调用。
    async def test_missing_usage_is_null_and_blocks_enforced_budget(self):
        budget = RunBudget(max_tokens=100)
        trace = Trace(Budget())
        trace.turn = 1
        client = QueueClient(["help"], usage={})
        llm = ObservedLLM(client, CONFIG, budget, trace, "command")
        with self.assertRaises(BudgetExceeded):
            await llm.complete([{"role": "user", "content": "hello"}])
        self.assertEqual(budget.missing_usage, 1)
        self.assertIsNone(trace.events[0]["output"]["usage"]["total_tokens"])
        with self.assertRaises(BudgetExceeded):
            await llm.complete([{"role": "user", "content": "again"}])
        self.assertEqual(len(client.requests), 1)

    # 校验模型调用超时时，ObservedLLM 会把该事件状态准确记为 error，不因上层捕获而遗漏。
    async def test_timeout_is_observed_even_if_caught_upstream(self):
        class SlowClient:
            async def complete(self, **kwargs):
                await asyncio.sleep(1)
        trace = Trace(Budget(timeout_seconds=0.02))
        llm = ObservedLLM(SlowClient(), CONFIG, RunBudget(), trace, "command")
        with self.assertRaises(TimeoutError):
            await llm.complete([{"role": "user", "content": "x"}])
        self.assertEqual(trace.events[0]["status"], "error")

    # 校验每次尝试都使用全新的独立数据库沙箱，前一次取消订单不会污染后一次的初始数据。
    async def test_fresh_sandbox_for_each_attempt(self):
        task = sample_task()
        first = await AgentAdapter(task.inputs, FIXTURE, QueueClient(["start flow cancel_order", "set slot if_cancel_order true"]), CONFIG, RunBudget()).run()
        second = await AgentAdapter(task.inputs, FIXTURE, QueueClient(["start flow cancel_order", "set slot if_cancel_order false"]), CONFIG, RunBudget()).run()
        self.assertEqual(first["final_db"]["order_info"]["a-pending"]["order_status"], "已取消")
        self.assertEqual(second["final_db"]["order_info"]["a-pending"]["order_status"], "待发货")

    # 校验多次重复测评保留全部尝试记录、不挑最好一次凑数，5 次中错 1 次即不过门禁。
    async def test_runner_keeps_all_repeats_and_does_not_choose_best_attempt(self):
        task = sample_task()
        outputs = [value for index in range(5) for value in ("start flow cancel_order",
                    "set slot if_cancel_order false" if index == 2 else "set slot if_cancel_order true")]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            report = await run_model(DATASET, [task], CONFIG, output, client=QueueClient(outputs))
            self.assertEqual(len(report["results"]), 5)
            self.assertEqual(report["summary"]["passed"], 4)
            self.assertEqual(report["summary"]["tasks_all_attempts_passed"], 0)
            self.assertFalse(report["summary"]["gate_passed"])
            self.assertEqual(len(list((output / "attempts").glob("*.json"))), 5)

    # 校验多进程并发（jobs>1）执行时，各 worker 的调用次数与 token 用量能完整汇总不丢失。
    async def test_parallel_workers_aggregate_usage_without_losing_calls(self):
        task = sample_task()
        def worker(inputs, dataset, config, budget, redactor):
            budget.calls = 1
            budget.tokens = 25
            return {"events": [], "turns": [
                {"turn": 1, "tracker": {"collecting": "if_cancel_order"}, "db_diff": []},
                {"turn": 2, "db": {"order_info": {"a-pending": {"order_status": "已取消"}}}, "db_diff": []}],
                "trace_id": "worker-test", "model_calls": 1}
        with tempfile.TemporaryDirectory() as directory, patch("harness.model_runner.isolated_attempt", side_effect=worker):
            report = await run_model(DATASET, [task], CONFIG, Path(directory) / "report", repeat=3, jobs=2)
        self.assertEqual(report["summary"]["usage"]["model_calls"], 3)
        self.assertEqual(report["summary"]["usage"]["total_tokens"], 75)
        self.assertEqual(report["summary"]["attempts"], 3)

    # 校验同时开启并发 worker（jobs>1）与总消费上限（max_tokens/max_cost）时在启动前直接报错拒绝。
    async def test_parallel_spending_cap_is_rejected_before_starting_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "run spending cap"):
                await run_model(DATASET, [sample_task()], CONFIG, Path(directory) / "report", jobs=2, max_tokens=100)

    # 校验底层请求抛异常时将 usage 记为未知缺失，并阻断已配置强预算约束的后续调用。
    async def test_transport_error_keeps_usage_unknown_and_stops_enforced_budget(self):
        budget = RunBudget(max_tokens=100)
        trace = Trace(Budget())
        llm = ObservedLLM(QueueClient([RuntimeError("provider failed")]), CONFIG, budget, trace, "command")
        with self.assertRaisesRegex(RuntimeError, "provider failed"):
            await llm.complete([{"role": "user", "content": "x"}])
        self.assertEqual(budget.missing_usage, 1)
        self.assertTrue(budget.blocked)


class ReportChecks(unittest.TestCase):
    # 校验没有标注命令期望的轮次即使解析通过，也不能计入 NLU 准确率以防虚高指标。
    def test_unlabelled_well_formed_commands_cannot_inflate_nlu_accuracy(self):
        task = sample_task()
        result = {"task_id": task.id, "domain": task.domain, "mode": "dialogue", "priority": "P0",
                  "passed": True, "first_failure": None, "live_command_calls": 1, "live_command_turns": [1],
                  "command_assertions": [{"id": "parse_t1", "passed": True}]}
        summary = summarize([result], [task], {task.id: 1}, RunBudget())
        self.assertEqual(summary["nlu"]["eligible_attempts"], 0)
        self.assertIsNone(summary["nlu"]["accuracy"])

    # 校验供应商未返回完整 token 字段时，缺失字段保持 None 而不默认填 0。
    def test_provider_missing_fields_are_not_zero_defaulted(self):
        raw = SimpleNamespace(response_metadata={"token_usage": {"prompt_tokens": 42}})
        usage = response_usage(LLMResponse(content="x", raw_response=raw, usage={"completion_tokens": 0}))
        self.assertEqual(usage["input_tokens"], 42)
        self.assertIsNone(usage["output_tokens"])
        self.assertIsNone(usage["total_tokens"])

    # 校验 Redactor 会脱敏环境变量密钥、URL 中的用户名密码及查询参数里的 api_key。
    def test_secret_values_and_url_auth_are_redacted(self):
        with patch.dict("os.environ", {"HARNESS_FAKE_API_KEY": "private-fixture-key"}):
            value = Redactor()({"api_key": "private-fixture-key", "message": "failure private-fixture-key",
                                "url": "https://person:password@example.org/v1?api_key=other"})
        self.assertNotIn("private-fixture-key", json.dumps(value))
        self.assertNotIn("password", value["url"])
        self.assertNotIn("api_key=other", value["url"])

    # 校验客户端工厂正确读取环境变量密钥并强制关闭缓存，且 public() 公开配置不泄露密钥。
    def test_client_factory_receives_env_credentials_and_cache_disabled(self):
        config = ModelConfig(model="test", api_key_env="HARNESS_TEST_API_KEY")
        with patch.dict("os.environ", {"HARNESS_TEST_API_KEY": "private-fixture-key"}), patch("harness.adapters.llm.create_llm_client") as factory:
            config.client()
            self.assertFalse(factory.call_args.kwargs["cache_enabled"])
            self.assertEqual(factory.call_args.kwargs["api_key"], "private-fixture-key")
            self.assertNotIn("private-fixture-key", json.dumps(config.public()))

    # 校验空结果或重复次数未达标时，不能报告稳定性达标或通过门禁。
    def test_low_repeat_and_empty_results_cannot_report_a_stable_gate(self):
        task = sample_task()
        summary = summarize([], [task], {task.id: 5}, RunBudget())
        self.assertFalse(summary["gate_passed"])
        result = {"task_id": task.id, "domain": task.domain, "mode": "dialogue", "priority": "P0",
                  "passed": True, "first_failure": None, "live_command_calls": 0, "command_assertions": []}
        summary = summarize([result], [task], {task.id: 1}, RunBudget())
        self.assertFalse(summary["gate_passed"])
        self.assertFalse(summary["repetitions_sufficient"])
        self.assertIsNone(summary["nlu"]["accuracy"])

    # 校验 compare_model 能识别“一过一败互相抵消”的断言回归，并在数据集指纹不同时拒绝对比。
    def test_comparison_detects_offsetting_regressions_and_rejects_other_dataset(self):
        report = {"manifest": {"profile": "model", "selected_suites": ["x"], "dataset_sha256": "same",
            "repetitions": {"x": 1}, "database_mode": "isolated"}, "summary": {"gate_passed": False},
            "results": [{"task_id": "x", "attempt": 1, "passed": False,
                "assertions": [{"id": "check_01", "passed": True}, {"id": "check_02", "passed": False}]}]}
        other = deepcopy(report)
        other["results"][0]["assertions"][0]["passed"] = False
        other["results"][0]["assertions"][1]["passed"] = True
        self.assertEqual(compare_model(report, other)["regressions"], ["x#1:check_01"])
        other["manifest"]["dataset_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare_model(report, other)

    # 校验 worker 子进程硬超时时不泄露标签/检查点，且能从 partial.json 抢救未完成事件并阻断预算。
    def test_worker_timeout_preserves_partial_evidence_and_blocks_budget(self):
        from subprocess import TimeoutExpired
        task = sample_task()
        budget = RunBudget(max_tokens=100)
        def timeout(command, **kwargs):
            runtime = Path(command[command.index("--input") + 1]).read_text(encoding="utf-8")
            self.assertNotIn("SHOULD_NEVER_ENTER_THE_MODEL", runtime)
            self.assertNotIn("checkpoints", runtime)
            partial = Path(command[command.index("--partial") + 1])
            partial.write_text(json.dumps({"trace_id": "partial", "events": [{"seq": 1, "turn": 1,
                "kind": "llm", "status": "running", "_start": 1}], "turns": [], "model_calls": 1}), encoding="utf-8")
            raise TimeoutExpired(command, 1)
        with patch("harness.model_runner.subprocess.run", side_effect=timeout):
            trace = isolated_attempt(task.inputs, DATASET, CONFIG, budget, Redactor())
        self.assertIn("ModelWorkerTimeout", trace["error"])
        self.assertEqual(trace["events"][0]["status"], "error")
        self.assertTrue(budget.blocked)

#regrade   0 次新模型调用，读取之前跑完保存下来的原始 attempts/*.json 轨迹，用**新版标准答案（检查点/标签）**重新打分并生成新报告
class RegradingChecks(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.task = sample_task()
        self.source = self.root / "source"
        (self.source / "attempts").mkdir(parents=True)
        manifest = capture(DATASET / "manifest.yml", "model", [self.task.id], None)
        manifest.update(model=CONFIG.public(), database_mode="isolated-test", jobs=1,
                        dataset_sha256="original-labels", repetitions={self.task.id: 5})
        results = []
        for number in range(1, 6):
            state = "待发货" if number == 5 else "已取消"
            trace = {"trace_id": f"independent-{number}", "events": [], "turns": [
                {"turn": 1, "tracker": {"collecting": "if_cancel_order"}, "db_diff": []},
                {"turn": 2, "db": {"order_info": {"a-pending": {"order_status": state}}}, "db_diff": []}]}
            artifact = f"attempts/{number}.json"
            (self.source / artifact).write_text(json.dumps({"runtime_input": self.task.inputs.model_dump(), "trace": trace}), encoding="utf-8")
            results.append({"task_id": self.task.id, "attempt": number, "artifact": artifact, "passed": True})
        self.report = {"manifest": manifest, "results": results, "summary": {"execution_complete": True}}
        self.path = self.source / "report.json"
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.report), encoding="utf-8")

    # 校验 regrade 不轻信旧报告中的 passed 结论，必须基于全部 5 份原始轨迹 0 模型调用重新评分。
    def test_original_verdict_is_not_trusted_and_all_five_traces_are_retained(self):
        with patch.object(ModelConfig, "client", side_effect=AssertionError("must not call a model")):
            report = regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])
        self.assertEqual(report["summary"]["attempts"], 5)
        self.assertEqual(report["summary"]["passed"], 4)
        self.assertEqual(report["summary"]["new_model_calls"], 0)
        self.assertFalse(report["summary"]["gate_passed"])

    # 校验仅修订检查点预期值（未改运行时输入）时，可以直接用旧轨迹重评分并反映新通过数。
    def test_labels_can_change_without_changing_runtime_input(self):
        self.task.checkpoints[1].expected = "待发货"
        report = regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])
        self.assertEqual(report["summary"]["passed"], 1)

    # 校验任务输入内容（如用户文本）发生改动后，regrade 拒绝复用旧轨迹、强制要求重新实测。
    def test_changed_input_requires_a_new_measurement(self):
        self.task.inputs.turns[0].text = "另一条新的用户请求"
        with self.assertRaisesRegex(ValueError, "Missing matching measurements"):
            regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])

    # 校验重复传入同一来源报告时 regrade 报错，防止靠重复来源挑最好结果。
    def test_duplicate_sources_cannot_be_used_to_choose_the_best_attempt(self):
        with self.assertRaisesRegex(ValueError, "Duplicate matching"):
            regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path, self.path])

    # 校验被测代码哈希或依赖包版本变动后，regrade 拒绝复用旧轨迹、要求重跑。
    def test_execution_version_or_dependency_change_requires_rerun(self):
        original = deepcopy(self.report)
        for kind in ("execution", "packages"):
            self.report = deepcopy(original)
            if kind == "execution":
                self.report["manifest"]["source_sha256"]["harness/adapters/agent.py"] = "different"
            else:
                self.report["manifest"]["packages"]["pydantic"] = "different"
            self.save()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])

    # 校验原报告缺少规定重复次数（如 5 次缺 1 次）时，regrade 报错拒绝补全。
    def test_missing_attempt_and_reused_trace_id_cannot_report_independence(self):
        self.report["results"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "Missing matching measurements"):
            regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])

    # 校验多个 attempt 复用同一个 trace_id 伪造多次独立尝试时，regrade 会检测并报错。
    def test_same_trace_cannot_stand_for_two_repetitions(self):
        artifact = self.source / "attempts/5.json"
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        payload["trace"]["trace_id"] = "independent-1"
        artifact.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "multiple independent attempts"):
            regrade(DATASET, [self.task], CONFIG, self.root / "new", [self.path])


class RoleRoutingChecks(unittest.IsolatedAsyncioTestCase):
    # 校验本地命令模型+云端通用模型的混合配置加载、环境变量覆写、禁止嵌套角色及密钥脱敏。
    def test_hybrid_local_command_config_validation_and_redaction(self):
        config = ModelConfig.load(DATASET / "model.local-command.yml")
        self.assertEqual(config.provider, "deepseek")
        self.assertEqual(config.for_role("nlg").model, "deepseek-chat")
        self.assertEqual(config.for_role("command").provider, "openai")
        self.assertEqual(config.for_role("command").model, "customer-command-20261108")
        self.assertEqual(config.for_role("command").max_tokens, 128)
        self.assertEqual(config.for_role("command").timeout_seconds, 90)
        self.assertNotIn("roles", CONFIG.public())

        with self.assertRaisesRegex(ValueError, "Nested role overrides"):
            ModelConfig(model="api-model", roles={"command": ModelConfig(model="cmd", roles={"nlg": ModelConfig(model="bad")})})
        with self.assertRaisesRegex(ValueError, "api_key_env is required"):
            ModelConfig(model="local", api_key_env=None)

        with patch.dict("os.environ", {
            "HARNESS_COMMAND_LLM_PROVIDER": "openai",
            "HARNESS_COMMAND_LLM_MODEL": "local-qwen-4b",
            "HARNESS_COMMAND_API_BASE_ENV": "HARNESS_TEST_CMD_BASE",
            "HARNESS_TEST_CMD_BASE": "http://127.0.0.1:8765/v1",
            "CUSTOM_ROLE_CRED": "role-secret-value",
        }):
            overridden = ModelConfig.load(DATASET / "model.yml")
            self.assertEqual(overridden.for_role("command").model, "local-qwen-4b")
            self.assertIsNone(overridden.for_role("command").api_key_env)
            redactor = Redactor(ModelConfig(model="api", roles={"command": ModelConfig(model="cmd", api_key_env="CUSTOM_ROLE_CRED")}))
            self.assertEqual(redactor("token role-secret-value"), "token [REDACTED]")

    # 校验 role_clients 按角色分别构造客户端（本地无 key 走 EMPTY），且公开配置不泄露密钥与内网地址。
    def test_role_clients_and_public_manifest_preserve_credentials(self):
        config = ModelConfig(
            provider="qwen",
            model="qwen-plus",
            api_key_env="HARNESS_TEST_API_KEY",
            roles={
                "command": ModelConfig(
                    provider="openai",
                    model="customer-command-20261108",
                    api_base_env="HARNESS_TEST_LOCAL_BASE",
                    api_key_env=None,
                    max_tokens=128,
                    timeout_seconds=90,
                )
            },
        )
        with patch.dict("os.environ", {
            "HARNESS_TEST_API_KEY": "api-secret-1234",
            "HARNESS_TEST_LOCAL_BASE": "http://127.0.0.1:8765/v1",
        }), patch("harness.adapters.llm.create_llm_client", side_effect=lambda **kw: SimpleNamespace(**kw)) as factory:
            clients = config.role_clients()
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(clients["default"].type, "qwen")
            self.assertEqual(clients["default"].api_key, "api-secret-1234")
            self.assertEqual(clients["command"].type, "openai")
            self.assertEqual(clients["command"].api_key, "EMPTY")
            self.assertEqual(clients["command"].api_base, "http://127.0.0.1:8765/v1")
            public = config.public()
            self.assertNotIn("api-secret-1234", json.dumps(public))
            self.assertNotIn("127.0.0.1", json.dumps(public))
            self.assertEqual(public["roles"]["command"]["model"], "customer-command-20261108")
            self.assertTrue(public["roles"]["command"]["endpoint_sha256"])

    # 校验 AgentAdapter 把 command 请求路由到本地模型、nlg 路由到云端 API，并按各自单价准确计费。
    async def test_agent_adapter_routes_command_to_local_and_other_roles_to_api(self):
        hybrid = ModelConfig(
            provider="qwen",
            model="qwen-plus",
            temperature=0.2,
            input_price_per_million=2.0,
            output_price_per_million=6.0,
            roles={
                "command": ModelConfig(
                    provider="openai",
                    model="customer-command-20261108",
                    api_base_env="HARNESS_TEST_LOCAL_BASE",
                    api_key_env=None,
                    temperature=0.0,
                    max_tokens=128,
                    timeout_seconds=90,
                    input_price_per_million=0.0,
                    output_price_per_million=0.0,
                )
            },
        )
        task = sample_task()
        task.inputs.nlg = True
        local_client = QueueClient(
            ["start flow cancel_order", "set slot if_cancel_order true"],
            usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            model="customer-command-20261108",
        )
        api_client = QueueClient(
            ["请问您确定要取消该订单吗？", "好的，您的订单已成功取消。"],
            usage={"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550},
            model="qwen-plus",
        )
        budget = RunBudget()
        trace = await AgentAdapter(
            task.inputs, FIXTURE, api_client, hybrid, budget,
            role_clients={"default": api_client, "command": local_client},
        ).run()
        self.assertIsNone(trace["error"])
        self.assertTrue(grade(task, trace)["passed"])
        self.assertEqual(len(local_client.requests), 2)
        self.assertEqual(len(api_client.requests), 2)
        self.assertTrue(all(r["parameters"]["max_tokens"] == 128 for r in local_client.requests))
        self.assertTrue(all(r["parameters"]["temperature"] == 0.0 for r in local_client.requests))
        llm_events = [e for e in trace["events"] if e["kind"] == "llm"]
        self.assertEqual([e["output"]["model"] for e in llm_events if e["input"]["role"] == "command"],
                         ["customer-command-20261108", "customer-command-20261108"])
        self.assertEqual([e["output"]["model"] for e in llm_events if e["input"]["role"] == "nlg"],
                         ["qwen-plus", "qwen-plus"])
        expected_api_cost = 2 * ((500 * 2.0 + 50 * 6.0) / 1_000_000)
        self.assertAlmostEqual(budget.cost, expected_api_cost)
        self.assertEqual(budget.missing_cost, 0)

    # 校验开启费用上限时要求所有角色显式配置单价，并在 summary.md 中正确展示混合角色模型摘要。
    async def test_run_model_validates_role_prices_and_writes_role_summary(self):
        incomplete_price = ModelConfig(
            model="qwen-plus",
            input_price_per_million=1.0,
            output_price_per_million=2.0,
            roles={"command": ModelConfig(provider="openai", model="local-cmd", api_base_env="LOCAL_BASE", api_key_env=None)},
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "explicit input/output prices"):
                await run_model(DATASET, [sample_task()], incomplete_price, Path(directory) / "bad", max_cost=1.0, client=QueueClient([]))
            summary_path = Path(directory) / "summary.md"
            write_summary({
                "manifest": {"model": incomplete_price.public()},
                "summary": {"tasks": 1, "passed": 1, "attempts": 1, "gate_passed": True,
                            "tasks_all_attempts_passed": 1, "repetitions_sufficient": True,
                            "pending_human_review": [], "by_domain": {"cancel": {"passed": 1, "attempts": 1, "pass_rate": 1.0}}},
                "results": [],
            }, summary_path)
            self.assertIn("qwen/qwen-plus (command=openai/local-cmd)", summary_path.read_text(encoding="utf-8"))

    # 校验独立工作进程 model_worker 启动时会正确构造并注入多角色客户端，跑通混合模型执行流程。
    def test_model_worker_instantiates_role_clients(self):
        from harness.workers import model_worker
        task = sample_task()
        task.inputs.nlg = True
        hybrid = ModelConfig(
            provider="qwen",
            model="qwen-plus",
            api_key_env="HARNESS_TEST_API_KEY",
            roles={
                "command": ModelConfig(
                    provider="openai",
                    model="customer-command-20261108",
                    api_base_env="HARNESS_TEST_LOCAL_BASE",
                    api_key_env=None,
                    max_tokens=128,
                    timeout_seconds=90,
                )
            },
        )
        local_client = QueueClient(["start flow cancel_order", "set slot if_cancel_order true"], model="customer-command-20261108")
        api_client = QueueClient(["请问您确定要取消该订单吗？", "好的，您的订单已成功取消。"], model="qwen-plus")
        def fake_factory(**kwargs):
            return local_client if kwargs["model"] == "customer-command-20261108" else api_client
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_file, result_file, partial_file = root / "in.json", root / "out.json", root / "partial.json"
            runtime_file.write_text(json.dumps({
                "inputs": task.inputs.model_dump(),
                "model": hybrid.model_dump(),
                "budget": {"max_tokens": None, "max_cost": None},
                "fixture": str(FIXTURE),
            }), encoding="utf-8")
            with patch.dict("os.environ", {
                "HARNESS_TEST_API_KEY": "api-secret-1234",
                "HARNESS_TEST_LOCAL_BASE": "http://127.0.0.1:8765/v1",
            }), patch("harness.adapters.llm.create_llm_client", side_effect=fake_factory), \
                 patch("sys.argv", ["model_worker", "--input", str(runtime_file), "--result", str(result_file), "--partial", str(partial_file)]):
                self.assertEqual(model_worker.main(), 0)
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            self.assertIsNone(payload["trace"]["error"])
            self.assertTrue(grade(task, payload["trace"])["passed"])
            self.assertEqual(len(local_client.requests), 2)
            self.assertEqual(len(api_client.requests), 2)
