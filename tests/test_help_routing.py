"""客服帮助命令的解析、完整执行链路和流程中途提问回归测试。"""

from copy import deepcopy
import unittest
from unittest.mock import AsyncMock, patch

from wj_ai.agent.actions import get_action
from wj_ai.agent.agent import Agent
from wj_ai.core.domain import Domain
from wj_ai.core.stores import create_tracker_store
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.commands import HelpCommand
from wj_ai.dialogue_understanding.commands.base import command_from_dict
from wj_ai.dialogue_understanding.flow import Flow, FlowsList
from wj_ai.dialogue_understanding.generator.command_parser import CommandParser
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.dialogue_understanding.processor.command_processor import CommandProcessor
from wj_ai.nlg.response_rephraser import ResponseRephraser
from wj_ai.policies import EnterpriseSearchPolicy, FlowPolicy, PolicyEnsemble
from wj_ai.shared.llm.base_client import LLMClient, LLMResponse


class HelpCommandTests(unittest.TestCase):
    def test_help_is_registered_and_parses_model_output(self):
        parser = CommandParser()
        for text in ("help", "HELP", "```\nhelp\n```", "1. `help`"):
            with self.subTest(text=text):
                result = parser.parse(text)
                self.assertFalse(result.errors)
                self.assertEqual(len(result.commands), 1)
                self.assertIsInstance(result.commands[0], HelpCommand)
                self.assertEqual(result.commands[0].to_dsl(), "help")
        self.assertIsInstance(command_from_dict({"command": "help"}), HelpCommand)

    def test_help_selects_action_without_changing_active_flow_or_slots(self):
        tracker = DialogueStateTracker(sender_id="help-command")
        tracker.start_flow("query_order")
        tracker.dialogue_stack.top_flow_frame().slot_to_collect = "order_id"
        before = deepcopy(tracker.dialogue_stack.as_dict())

        result = CommandProcessor().process([HelpCommand()], tracker)

        self.assertTrue(result.success)
        self.assertEqual(result.next_action, "action_handle_help")
        self.assertEqual(tracker.dialogue_stack.as_dict(), before)
        self.assertIsNone(tracker.get_slot("order_id"))


class HelpRoutingTests(unittest.IsolatedAsyncioTestCase):
    def make_agent(self, *, rephrase=False):
        self.command_client = AsyncMock(spec=LLMClient)
        self.command_client.complete.return_value = LLMResponse(content="help")
        self.reply_client = AsyncMock(spec=LLMClient)
        self.domain = Domain.from_dict({
            "slots": {"order_id": {"type": "text"}},
            "responses": {
                "utter_ask_order_id": [{"text": "请提供订单号。"}],
                "utter_order_ready": [{"text": "已收到订单号。"}],
                "utter_can_do_something_else": [{"text": "还有其他需要吗？"}],
                "utter_default": [{"text": "我可以帮助您处理订单、物流和售后问题。"}],
            },
        })
        flows = FlowsList([Flow.from_dict("query_order", {
            "description": "查询订单详情",
            "steps": [{"collect": "order_id"}, {"action": "utter_order_ready"}],
        })])
        agent = Agent(
            domain=self.domain,
            flows=flows,
            tracker_store=create_tracker_store("memory"),
            command_generator=LLMCommandGenerator(llm_client=self.command_client),
            policy_ensemble=PolicyEnsemble([
                FlowPolicy(flows=flows),
                EnterpriseSearchPolicy(llm_client=self.reply_client),
            ]),
            nlg_generator=ResponseRephraser(llm_client=self.reply_client) if rephrase else None,
        )
        self.addAsyncCleanup(agent.close)
        return agent

    async def test_capability_question_executes_help_and_skips_free_generation(self):
        agent = self.make_agent(rephrase=True)
        with patch("wj_ai.agent.graph.nodes.action.get_action", wraps=get_action) as lookup:
            response = await agent.handle_message("你能为我干什么", sender_id="help-menu")

        lookup.assert_called_once_with("action_handle_help")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(len(response.messages), 1)
        text = response.messages[0]["text"]
        for supported in ("订单", "物流", "收货信息", "退货", "换货"):
            self.assertIn(supported, text)
        for unsupported in ("写作", "编程", "翻译", "健身"):
            self.assertNotIn(unsupported, text)
        self.assertFalse(response.messages[0]["metadata"]["rephrase"])
        self.reply_client.complete.assert_not_awaited()
        self.command_client.complete.assert_awaited_once()

        tracker = await agent.get_tracker("help-menu")
        self.assertEqual(tracker.latest_action_name, "action_handle_help")
        self.assertEqual(tracker.get_messages_for_llm()[-1]["content"], text)
        self.assertEqual(tracker.to_dict()["dialogue_turns"][-1]["commands"], [{"command": "help"}])

    async def test_help_during_collection_preserves_flow_and_can_resume(self):
        agent = self.make_agent()
        self.command_client.complete.side_effect = [
            LLMResponse(content="start flow query_order"),
            LLMResponse(content="help"),
            LLMResponse(content='set slot order_id "order-123"'),
        ]
        await agent.handle_message("帮我查订单", sender_id="help-in-flow")
        tracker = await agent.get_tracker("help-in-flow")
        before = deepcopy(tracker.dialogue_stack.as_dict())
        self.assertEqual(tracker.active_flow, "query_order")

        response = await agent.handle_message("你有什么功能", sender_id="help-in-flow")
        tracker = await agent.get_tracker("help-in-flow")

        self.assertIsNone(response.metadata["error"])
        self.assertEqual(len(response.messages), 1)
        self.assertIn("电商客服助手", response.messages[0]["text"])
        self.assertEqual(tracker.dialogue_stack.as_dict(), before)
        self.assertIsNone(tracker.get_slot("order_id"))

        response = await agent.handle_message("order-123", sender_id="help-in-flow")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(response.messages[0]["text"], "已收到订单号。")
        self.assertIsNone((await agent.get_tracker("help-in-flow")).active_flow)
        self.reply_client.complete.assert_not_awaited()

    async def test_out_of_scope_command_uses_customer_service_fallback(self):
        agent = self.make_agent()
        self.command_client.complete.return_value = LLMResponse(content="cannot_handle")

        response = await agent.handle_message("帮我写一段 Python 代码")

        self.assertIsNone(response.metadata["error"])
        self.assertEqual(response.messages[0]["text"], "我可以帮助您处理订单、物流和售后问题。")
        self.reply_client.complete.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
