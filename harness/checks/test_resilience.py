"""执行次数、模型异常与不可解析输出的确定性边界。"""

from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from wj_ai.agent.graph.edges import should_continue
from wj_ai.agent.graph.nodes.guard import guard_node
from wj_ai.core.tracker import DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.shared.llm.base_client import LLMResponse


class ResilienceChecks(unittest.IsolatedAsyncioTestCase):
    def tracker(self):
        tracker = DialogueStateTracker("harness-error")
        tracker.update_with_message(UserMessage(text="查询订单"))
        return tracker

    async def test_repeated_actions_stop_at_configured_budget(self):
        for count in range(3):
            state = {"action_count": count, "max_actions": 3, "node_history": []}
            self.assertNotIn("error", await guard_node(state))
            self.assertEqual(should_continue(state), "policy")
        state = {"action_count": 3, "max_actions": 3, "node_history": []}
        guarded = await guard_node(state)
        self.assertTrue(guarded["is_finished"])
        self.assertIn("最大动作数", guarded["error"])
        self.assertEqual(should_continue({**state, **guarded}), "response")

    async def test_malformed_model_output_cannot_start_a_business_flow(self):
        client = SimpleNamespace(complete=AsyncMock(return_value=LLMResponse(content="这不是合法命令")))
        tracker = self.tracker()
        result = await LLMCommandGenerator(llm_client=client).generate(tracker)
        self.assertEqual([command.command_name() for command in result.commands], ["cannot_handle"])
        self.assertTrue(result.metadata["parse_errors"])
        self.assertIsNone(tracker.active_flow)

    async def test_model_exception_becomes_error_command_without_slot_changes(self):
        client = SimpleNamespace(complete=AsyncMock(side_effect=RuntimeError("fixture model error")))
        tracker = self.tracker()
        result = await LLMCommandGenerator(llm_client=client).generate(tracker)
        self.assertEqual([command.command_name() for command in result.commands], ["error"])
        self.assertIn("error", result.metadata)
        self.assertEqual(tracker.slots, {})
        self.assertIsNone(tracker.active_flow)
