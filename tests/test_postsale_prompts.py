"""通过实际消息处理图检查售后流程每次只询问一个待填槽位。"""

from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import ecs_demo.actions as demo_actions
from ecs_demo.actions import db_table_class
from ecs_demo.actions.action_postsale import ActionCheckPostsaleEligible
from wj_ai.agent.actions import ActionResult, get_action
from wj_ai.agent.graph.builder import build_message_processing_graph
from wj_ai.agent.graph.state import create_initial_state
from wj_ai.core.domain import Domain
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.dialogue_understanding.processor.command_processor import CommandProcessor
from wj_ai.policies.flow_policy import FlowPolicy
from wj_ai.policies.policy_ensemble import PolicyEnsemble


PROJECT = Path(__file__).resolve().parents[1] / "ecs_demo"


class PostsalePromptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.domain = Domain.load(PROJECT / "domain")
        self.flows = FlowLoader().load(PROJECT / "data" / "flows")
        self.tracker = DialogueStateTracker(
            sender_id="postsale-prompts-test", slots=deepcopy(self.domain.slots),
        )
        self.graph = build_message_processing_graph()
        self.processor = CommandProcessor(domain=self.domain, flows=self.flows.flows)
        self.ensemble = PolicyEnsemble([FlowPolicy(flows=self.flows)])
        client = SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(
            content="start flow apply_postsale", model="test", usage={}, latency=0,
        )))
        self.generator = LLMCommandGenerator(llm_client=client)

        # 外部数据库查询由固定订单替代，资格判断和图中其余步骤使用真实实现。
        db = SimpleNamespace(SessionLocal=MagicMock())
        session = db.SessionLocal.return_value.__enter__.return_value
        query = session.query.return_value
        query.join.return_value = query
        query.options.return_value = query
        query.filter.return_value = query
        self.query = query
        self.order = SimpleNamespace(
            order_status="已签收",
            order_status_=SimpleNamespace(status_code=330),
            delivered_time=datetime.now(), create_time=datetime.now(),
        )
        query.first.return_value = self.order
        self.enterContext(patch.dict("sys.modules", {
            "actions": demo_actions,
            "actions.db": db,
            "actions.db_table_class": db_table_class,
        }))
        order_prompt = ActionResult(responses=[{
            "text": "请选择要申请售后的订单：",
            "buttons": [{"title": "订单 04", "payload": "/SetSlots(order_id=ord_demo_1001_04)"}],
        }])
        self.ask_order = SimpleNamespace(run=AsyncMock(return_value=order_prompt))
        self.apply = SimpleNamespace(run=AsyncMock(return_value=ActionResult(
            responses=[{"text": "售后申请已提交"}],
        )))
        custom_actions = {
            "action_ask_order_id": self.ask_order,
            "action_check_postsale_eligible": ActionCheckPostsaleEligible(),
            "action_apply_postsale": self.apply,
        }
        self.enterContext(patch(
            "wj_ai.agent.graph.nodes.action.get_action",
            side_effect=lambda name: custom_actions.get(name) or get_action(name),
        ))

    async def run_turn(self, message):
        state = create_initial_state(
            tracker=self.tracker, input_message=message,
            domain=self.domain, flows=self.flows,
            command_generator=self.generator, command_processor=self.processor,
            policy_ensemble=self.ensemble,
        )
        result = await self.graph.ainvoke(state)
        self.assertIsNone(result.get("error"))
        # 模拟下一条消息前从持久化状态重新加载。
        self.tracker = DialogueStateTracker.from_dict(
            result["tracker"].to_dict(), domain_slots=self.domain.slots,
        )
        return result["final_responses"]

    async def test_start_asks_for_order_once_and_waits(self):
        responses = await self.run_turn("我要申请售后")
        self.assertEqual(len(responses), 1, responses)
        self.ask_order.run.assert_awaited_once()
        frame = self.tracker.dialogue_stack.top_flow_frame()
        self.assertEqual(frame.slot_to_collect, "order_id")
        self.assertIsNone(self.tracker.get_slot("order_id"))

    async def test_selecting_order_asks_type_once_with_consistent_choices(self):
        await self.run_turn("我要申请售后")
        responses = await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        text = "\n".join(response["text"] for response in responses)
        self.assertEqual(text.count("请选择售后类型"), 1, responses)
        self.assertIn("1. 退款", text)
        self.assertIn("2. 退货", text)
        self.assertIn("3. 换货", text)
        self.assertEqual(
            [button["payload"] for button in responses[-1]["buttons"]],
            ["/SetSlots(postsale_type=退款)", "/SetSlots(postsale_type=退货)",
             "/SetSlots(postsale_type=换货)"],
        )
        frame = self.tracker.dialogue_stack.top_flow_frame()
        self.assertEqual(frame.step_id, "collect_type")
        self.assertEqual(frame.slot_to_collect, "postsale_type")

    async def test_selecting_type_asks_reason_once_and_preserves_selection(self):
        await self.run_turn("我要申请售后")
        type_responses = await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        exchange_button = type_responses[-1]["buttons"][2]
        responses = await self.run_turn(exchange_button["payload"])
        self.assertEqual(len(responses), 1, responses)
        self.assertEqual(responses[0]["text"], "请说明您申请售后的原因：")
        self.assertEqual(self.tracker.get_slot("postsale_type"), "换货")
        frame = self.tracker.dialogue_stack.top_flow_frame()
        self.assertEqual(frame.step_id, "collect_reason")
        self.assertEqual(frame.slot_to_collect, "postsale_reason")

    async def assert_rejected_without_followup(self, expected_text):
        await self.run_turn("我要申请售后")
        responses = await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        self.assertEqual([response["text"] for response in responses], [expected_text])
        self.assertIsNone(self.tracker.active_flow)
        self.assertIs(self.tracker.get_slot("postsale_eligible"), False)
        # 模拟用户继续点击旧按钮、发送原因，不能恢复被拒绝的申请。
        await self.run_turn("/SetSlots(postsale_type=退货)")
        await self.run_turn("/SetSlots(postsale_reason=商品破损)")
        self.apply.run.assert_not_awaited()

    async def test_expired_order_stops_before_asking_type(self):
        self.order.order_status = "已完成"
        self.order.order_status_.status_code = 500
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        await self.assert_rejected_without_followup("抱歉，该订单已超过7天售后期限。")

    async def test_undelivered_order_stops_before_asking_type(self):
        self.order.order_status_.status_code = 320
        self.order.delivered_time = None
        await self.assert_rejected_without_followup(
            "抱歉，该订单当前状态不支持售后申请。需要订单已签收后才能申请售后。",
        )

    async def test_missing_order_stops_before_asking_type(self):
        self.query.first.return_value = None
        await self.assert_rejected_without_followup("未找到该订单。")

    async def test_database_error_stops_before_asking_type(self):
        self.query.first.side_effect = RuntimeError("模拟查询失败")
        with self.assertLogs("ecs_demo.actions.action_postsale", level="ERROR"):
            await self.assert_rejected_without_followup("检查售后资格时出错，请稍后重试。")

    async def test_successful_flow_resets_eligibility_for_next_application(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        self.assertIs(self.tracker.get_slot("postsale_eligible"), True)
        await self.run_turn("/SetSlots(postsale_type=换货)")
        await self.run_turn("/SetSlots(postsale_reason=商品破损)")
        self.apply.run.assert_awaited_once()
        self.assertIsNone(self.tracker.active_flow)
        self.assertIs(self.tracker.get_slot("postsale_eligible"), False)


if __name__ == "__main__":
    unittest.main()
