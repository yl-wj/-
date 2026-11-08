"""通过实际消息处理图检查售后流程每次只询问一个待填槽位。"""

from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import ecs_demo.actions as demo_actions
from ecs_demo.actions import db_table_class
from ecs_demo.actions.action_order import ActionAskOrderId
from ecs_demo.actions.action_postsale import (
    ActionApplyPostsale,
    ActionAskPostsaleTypeConfirmed,
    ActionCheckPostsaleEligible,
    ActionCheckPostsaleTypeConfirmation,
)
from wj_ai.agent.actions import ActionResult, get_action
from wj_ai.agent.graph.builder import build_message_processing_graph
from wj_ai.agent.graph.state import create_initial_state
from wj_ai.core.domain import Domain
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.dialogue_understanding.processor.command_processor import CommandProcessor
from wj_ai.policies.enterprise_search_policy import EnterpriseSearchPolicy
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
        self.client = SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(
            content="start flow apply_postsale", model="test", usage={}, latency=0,
        )))
        self.generator = LLMCommandGenerator(llm_client=self.client)

        # 外部数据库查询由固定订单替代，资格判断和图中其余步骤使用真实实现。
        db = SimpleNamespace(SessionLocal=MagicMock())
        session = db.SessionLocal.return_value.__enter__.return_value
        self.session = session
        query = session.query.return_value
        query.join.return_value = query
        query.options.return_value = query
        query.filter.return_value = query
        query.filter_by.return_value = query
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
            "buttons": [
                {"title": "订单 04", "payload": "/SetSlots(order_id=ord_demo_1001_04)"},
                {"title": "订单 06", "payload": "/SetSlots(order_id=ord_demo_1001_06)"},
                {"title": "返回", "payload": "/SetSlots(order_id=false)"},
            ],
        }])
        self.ask_order = SimpleNamespace(run=AsyncMock(return_value=order_prompt))
        self.apply = SimpleNamespace(run=AsyncMock(return_value=ActionResult(
            responses=[{"text": "售后申请已提交"}],
        )))
        custom_actions = {
            "action_ask_order_id": self.ask_order,
            "action_check_postsale_eligible": ActionCheckPostsaleEligible(),
            "action_check_postsale_type_confirmation": ActionCheckPostsaleTypeConfirmation(),
            "action_ask_postsale_type_confirmed": ActionAskPostsaleTypeConfirmed(),
            "action_apply_postsale": self.apply,
        }
        self.enterContext(patch(
            "wj_ai.agent.graph.nodes.action.get_action",
            side_effect=lambda name: custom_actions.get(name) or get_action(name),
        ))

    async def run_turn(self, message, command="start flow apply_postsale"):
        self.client.complete.return_value.content = command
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

    async def test_start_clears_order_and_application_values_from_old_buttons(self):
        # 兼容旧版本已保存的残留槽值，重新申请时必须重新选择。
        for name, value in {
            "order_id": "ord_demo_1001_10", "postsale_type": "退货",
            "postsale_type_confirmed": True,
            "postsale_reason": "上一次申请的原因", "postsale_eligible": True,
            "order_query_scope": "before_shipped",
            "goto": "action_ask_order_id_before_shipped",
        }.items():
            self.tracker.set_slot(name, value)
        self.query.first.reset_mock()

        responses = await self.run_turn("我要申请售后")

        self.assertEqual([r["text"] for r in responses], ["请选择要申请售后的订单："])
        self.query.first.assert_not_called()
        for name in ("order_id", "postsale_type", "postsale_type_confirmed", "postsale_reason"):
            self.assertIsNone(self.tracker.get_slot(name), name)
        self.assertIs(self.tracker.get_slot("postsale_eligible"), False)
        self.assertEqual(self.tracker.get_slot("order_query_scope"), "after_delivered")
        self.apply.run.assert_not_awaited()

    async def test_rejected_order_button_can_be_clicked_repeatedly(self):
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        order_buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
        llm_calls = self.client.complete.await_count

        for _ in range(2):
            responses = await self.run_turn(order_buttons[0]["payload"])
            self.assertEqual([r["text"] for r in responses], [
                "抱歉，该订单已超过7天售后期限。", "请选择要申请售后的订单：",
            ])
            self.assertIsNone(self.tracker.get_slot("order_id"))
            frame = self.tracker.dialogue_stack.top_flow_frame()
            self.assertEqual(frame.slot_to_collect, "order_id")

        self.assertEqual(self.query.first.call_count, 2)
        self.assertEqual(self.client.complete.await_count, llm_calls)
        self.apply.run.assert_not_awaited()

    async def test_another_order_button_after_rejection_is_checked_and_can_submit(self):
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        order_buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
        await self.run_turn(order_buttons[0]["payload"])

        self.order.delivered_time = datetime.now()
        responses = await self.run_turn(order_buttons[1]["payload"])

        self.assertEqual(self.tracker.get_slot("order_id"), "ord_demo_1001_06")
        self.assertIn("订单 ord_demo_1001_06 符合售后条件。", responses[0]["text"])
        self.assertIn("请选择售后类型", responses[1]["text"])
        self.assertEqual(self.query.first.call_count, 2)
        self.apply.run.assert_not_awaited()

        def submit(tracker, *args, **kwargs):
            self.assertEqual(tracker.get_slot("order_id"), "ord_demo_1001_06")
            return ActionResult(responses=[{"text": "售后申请已提交"}])

        self.apply.run.side_effect = submit
        await self.run_turn("/SetSlots(postsale_type=换货)")
        await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")
        self.apply.run.assert_awaited_once()

    async def test_requesting_postsale_again_after_rejection_still_asks_for_order(self):
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        order_buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
        await self.run_turn(order_buttons[0]["payload"])
        await self.run_turn(order_buttons[1]["payload"])
        checked_orders = self.query.first.call_count

        responses = await self.run_turn("我要申请售后")

        self.assertEqual([r["text"] for r in responses], ["请选择要申请售后的订单："])
        self.assertEqual(self.query.first.call_count, checked_orders)
        self.assertIsNone(self.tracker.get_slot("order_id"))
        self.apply.run.assert_not_awaited()

    async def test_return_button_ends_initial_selection_and_reselection(self):
        for after_rejection in (False, True):
            with self.subTest(after_rejection=after_rejection):
                order_buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
                if after_rejection:
                    self.order.delivered_time = datetime.now() - timedelta(days=30)
                    await self.run_turn(order_buttons[0]["payload"])
                checked_orders = self.query.first.call_count

                responses = await self.run_turn(order_buttons[-1]["payload"])

                self.assertEqual(responses, [])
                self.assertIsNone(self.tracker.active_flow)
                self.assertIsNone(self.tracker.get_slot("order_id"))
                self.assertEqual(self.query.first.call_count, checked_orders)
                self.apply.run.assert_not_awaited()

    async def test_old_order_button_after_return_replies_without_setting_slots(self):
        buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
        await self.run_turn(buttons[-1]["payload"])
        self.tracker.record_pattern("completed")
        llm_calls = self.client.complete.await_count

        responses = await self.run_turn(buttons[0]["payload"])

        self.assertEqual(len(responses), 1)
        self.assertIn("已结束", responses[0]["text"])
        self.assertIn("我要申请售后", responses[0]["text"])
        self.assertIsNone(self.tracker.active_flow)
        self.assertIsNone(self.tracker.get_slot("order_id"))
        self.assertEqual(self.client.complete.await_count, llm_calls)
        self.query.first.assert_not_called()
        self.apply.run.assert_not_awaited()
        responses = await self.run_turn("我要申请售后")
        self.assertEqual(responses[0]["text"], "请选择要申请售后的订单：")

    async def test_reselection_uses_real_order_list_and_marks_unavailable_orders(self):
        self.order.order_id = "ord_demo_1001_04"
        self.order.order_detail = [SimpleNamespace(sku_name="测试商品", sku_count=1)]
        another_order = SimpleNamespace(
            order_id="ord_demo_1001_06", order_status="已签收",
            order_status_=SimpleNamespace(status_code=330),
            delivered_time=datetime.now(), create_time=datetime.now(), order_detail=[],
        )
        self.query.order_by.return_value = self.query
        self.query.all.return_value = [self.order, another_order]
        self.ask_order.run.side_effect = ActionAskOrderId().run
        buttons = (await self.run_turn("我要申请售后"))[0]["buttons"]
        self.assertFalse(buttons[0].get("disabled", False))
        self.order.delivered_time = datetime.now() - timedelta(days=30)

        responses = await self.run_turn(buttons[0]["payload"])
        choices = responses[-1]["buttons"]
        self.assertTrue(choices[0]["disabled"])
        self.assertIn("超过7天", choices[0]["description"])
        self.assertFalse(choices[1].get("disabled", False))
        self.assertEqual(self.tracker.active_flow, "apply_postsale")

        self.query.first.return_value = another_order
        responses = await self.run_turn(choices[1]["payload"])
        self.assertIn("ord_demo_1001_06 符合售后条件", responses[0]["text"])
        self.assertIn("请选择售后类型", responses[1]["text"])
        self.assertEqual(self.tracker.get_slot("order_id"), "ord_demo_1001_06")

    async def test_order_list_explains_when_every_order_is_unavailable(self):
        self.order.order_id = "ord_demo_1001_04"
        self.order.order_status = "售后中"
        self.order.order_detail = []
        self.query.order_by.return_value = self.query
        self.query.all.return_value = [self.order]
        self.ask_order.run.side_effect = ActionAskOrderId().run

        responses = await self.run_turn("我要申请售后")

        self.assertIn("没有可申请售后的订单", responses[0]["text"])
        button, back = responses[0]["buttons"]
        self.assertTrue(button["disabled"])
        self.assertIn("进行中的售后", button["description"])
        self.assertEqual(back["payload"], "/SetSlots(order_id=false)")
        self.assertFalse(back.get("disabled", False))
        self.apply.run.assert_not_awaited()

    async def test_legacy_query_scope_still_uses_postsale_order_options(self):
        self.order.order_id = "ord_demo_1001_04"
        self.order.order_status = "售后中"
        self.order.order_detail = []
        self.query.order_by.return_value = self.query
        self.query.all.return_value = [self.order]
        self.tracker.set_slot("goto", "action_ask_order_id_after_delivered")

        result = await ActionAskOrderId().run(self.tracker)

        self.assertIn("没有可申请售后的订单", result.responses[0]["text"])
        self.assertTrue(result.responses[0]["buttons"][0]["disabled"])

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

    async def test_typed_numbers_select_the_same_types_as_buttons(self):
        for number, expected_type in enumerate(("退款", "退货", "换货"), 1):
            with self.subTest(number=number):
                await self.run_turn("我要申请售后")
                await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
                # 模拟截图中的 LLM 原样输出数字，经过真实解析器和消息处理图。
                responses = await self.run_turn(
                    str(number), f"set slot postsale_type {number}",
                )
                self.assertEqual(self.tracker.get_slot("postsale_type"), expected_type)
                self.assertEqual(
                    [response["text"] for response in responses],
                    ["请说明您申请售后的原因："],
                )
                await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")
                self.assertEqual(self.apply.run.await_count, number)

    async def test_invalid_types_wait_for_a_valid_selection(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        for value in ("维修", "99", "0", "-1"):
            with self.subTest(value=value):
                responses = await self.run_turn(value, f"set slot postsale_type {value}")
                self.assertIsNone(self.tracker.get_slot("postsale_type"))
                frame = self.tracker.dialogue_stack.top_flow_frame()
                self.assertEqual(frame.slot_to_collect, "postsale_type")
                self.assertIn("请选择售后类型", responses[0]["text"])
                self.apply.run.assert_not_awaited()
        await self.run_turn("3", "set slot postsale_type 3")
        self.assertEqual(self.tracker.get_slot("postsale_type"), "换货")
        await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")
        self.apply.run.assert_awaited_once()

    async def test_typed_three_submits_an_exchange_application(self):
        self.order.receive_id = "receive-test"
        self.order.order_detail = [SimpleNamespace(
            order_detail_id="detail-test", final_amount=Decimal("10.00"),
        )]
        self.apply.run.side_effect = ActionApplyPostsale().run
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        await self.run_turn("3", "set slot postsale_type 3")
        responses = await self.run_turn(
            "商品有破损，想换一个新的", "set slot postsale_reason 商品有破损，想换一个新的",
        )
        self.session.add.assert_called_once()
        postsale = self.session.add.call_args.args[0]
        self.assertEqual(postsale.postsale_type, "换货")
        self.assertEqual(postsale.postsale_status, "换货待审核")
        self.assertIsNone(postsale.refund_amount)
        self.session.commit.assert_called_once()
        self.assertIn("申请类型: 换货", responses[0]["text"])

    async def test_command_prompt_maps_numbers_to_canonical_types(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        prompt = self.generator.prompt_builder.build_prompt(
            self.tracker, self.domain, self.flows.flows,
        )
        self.assertIn('"type":"categorical"', prompt)
        for number, value in enumerate(("退款", "退货", "换货"), 1):
            self.assertIn(f'编号 {number}、第 {number} 项 = {value} → set slot postsale_type "{value}"', prompt)
        self.assertNotIn('用户说"2" → `set slot postsale_type 2`', prompt)

    async def test_spoken_return_is_confirmed_before_creating_return_application(self):
        self.order.receive_id = "receive-test"
        self.order.order_detail = [SimpleNamespace(
            order_detail_id="detail-test", final_amount=Decimal("10.00"),
        )]
        self.apply.run.side_effect = ActionApplyPostsale().run
        await self.run_turn("我要申请售后。")
        await self.run_turn("ord_demo_1001_04", 'set slot order_id "ord_demo_1001_04"')

        # 模拟模型按语义识别出规范值，确认与提交由真实 Flow 和 Action 决定。
        responses = await self.run_turn(
            "我想把东西退回去，然后把钱退给我。", 'set slot postsale_type "退货"',
        )
        self.assertEqual(len(responses), 1, responses)
        self.assertIn("退货退款", responses[0]["text"])
        self.assertIn("请确认是否选择“退货”", responses[0]["text"])
        self.assertFalse(responses[0]["metadata"]["rephrase"])
        self.assertEqual(self.tracker.get_slot("postsale_type"), "退货")
        self.assertIsNone(self.tracker.get_slot("postsale_type_confirmed"))
        self.assertIsNone(self.tracker.get_slot("postsale_reason"))
        self.assertEqual(
            self.tracker.dialogue_stack.top_flow_frame().slot_to_collect,
            "postsale_type_confirmed",
        )
        self.session.add.assert_not_called()
        self.session.commit.assert_not_called()

        responses = await self.run_turn(
            "对，选择退货。", "set slot postsale_type_confirmed true",
        )
        self.assertEqual([r["text"] for r in responses], ["请说明您申请售后的原因："])
        self.assertIs(self.tracker.get_slot("postsale_type_confirmed"), True)
        self.session.add.assert_not_called()

        responses = await self.run_turn(
            "商品与描述不符。", 'set slot postsale_reason "商品与描述不符。"',
        )
        self.session.add.assert_called_once()
        postsale = self.session.add.call_args.args[0]
        self.assertEqual(postsale.postsale_type, "退货")
        self.assertEqual(postsale.postsale_status, "退货待审核")
        self.assertEqual(postsale.refund_amount, Decimal("10.00"))
        self.assertEqual(postsale.postsale_reason, "商品与描述不符。")
        self.session.commit.assert_called_once()
        self.assertIn("退货退款申请已提交", responses[0]["text"])
        self.assertIsNone(self.tracker.get_slot("postsale_type_confirmed"))

    async def test_other_spoken_types_wait_for_confirmation_and_accept_short_yes(self):
        cases = (
            ("东西我留着，只把钱退给我", "退款", "不退回商品", "对"),
            ("这个寄回去，给我换个新的", "换货", "更换商品", "是的"),
        )
        for index, (message, expected_type, description, confirmation) in enumerate(cases):
            with self.subTest(expected_type=expected_type):
                await self.run_turn("我要申请售后")
                await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
                responses = await self.run_turn(message, f'set slot postsale_type "{expected_type}"')
                self.assertIn(description, responses[0]["text"])
                self.assertIn("请确认", responses[0]["text"])
                self.assertEqual(self.apply.run.await_count, index)
                self.assertIsNone(self.tracker.get_slot("postsale_type_confirmed"))

                responses = await self.run_turn(confirmation, "set slot postsale_type_confirmed true")
                self.assertEqual([r["text"] for r in responses], ["请说明您申请售后的原因："])
                self.assertEqual(self.tracker.get_slot("postsale_type"), expected_type)
                await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")
                self.assertEqual(self.apply.run.await_count, index + 1)

    async def test_rejecting_inferred_type_clears_it_and_allows_another_type(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        await self.run_turn("把东西退回去退钱", 'set slot postsale_type "退货"')

        responses = await self.run_turn("不是，我要换货", "set slot postsale_type_confirmed false")

        self.assertIn("请选择售后类型", responses[0]["text"])
        self.assertIsNone(self.tracker.get_slot("postsale_type"))
        self.assertIsNone(self.tracker.get_slot("postsale_type_confirmed"))
        self.assertIsNone(self.tracker.get_slot("postsale_reason"))
        self.assertEqual(self.tracker.get_slot("order_id"), "ord_demo_1001_04")
        self.assertEqual(self.tracker.dialogue_stack.top_flow_frame().slot_to_collect, "postsale_type")
        self.apply.run.assert_not_awaited()

        responses = await self.run_turn("换货", 'set slot postsale_type "换货"')
        self.assertEqual([r["text"] for r in responses], ["请说明您申请售后的原因："])
        self.assertEqual(self.tracker.get_slot("postsale_type"), "换货")
        self.assertIs(self.tracker.get_slot("postsale_type_confirmed"), True)
        await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")
        self.apply.run.assert_awaited_once()

    async def test_confirmation_buttons_accept_and_reject_the_inferred_type(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                await self.run_turn("我要申请售后")
                await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
                responses = await self.run_turn("把东西退回去退钱", 'set slot postsale_type "退货"')
                llm_calls = self.client.complete.await_count
                button = responses[0]["buttons"][0 if accepted else 1]

                responses = await self.run_turn(button["payload"])

                self.assertEqual(self.client.complete.await_count, llm_calls)
                if accepted:
                    self.assertEqual([r["text"] for r in responses], ["请说明您申请售后的原因："])
                    self.assertIs(self.tracker.get_slot("postsale_type_confirmed"), True)
                else:
                    self.assertIn("请选择售后类型", responses[0]["text"])
                    self.assertIsNone(self.tracker.get_slot("postsale_type"))
                    await self.run_turn("/SetSlots(postsale_type=换货)")
                await self.run_turn("商品有破损", "set slot postsale_reason 商品有破损")

    async def test_reason_and_old_type_buttons_do_not_bypass_confirmation(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        await self.run_turn("把东西退回去退钱", 'set slot postsale_type "退货"')

        for message, command in (
            ("商品有破损", "set slot postsale_reason 商品有破损"),
            ("/SetSlots(postsale_type=退款)", ""),
        ):
            with self.subTest(message=message):
                responses = await self.run_turn(message, command)
                self.assertIn("请确认是否选择“退货”", responses[0]["text"])
                self.assertEqual(self.tracker.get_slot("postsale_type"), "退货")
                self.assertIsNone(self.tracker.get_slot("postsale_type_confirmed"))
                self.assertIsNone(self.tracker.get_slot("postsale_reason"))
                self.apply.run.assert_not_awaited()

    async def test_command_prompt_explains_semantics_and_the_pending_confirmation(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        prompt = self.generator.prompt_builder.build_prompt(self.tracker, self.domain, self.flows.flows)
        for rule in ("退款=只退钱并保留商品", "退货=退回商品且退款", "换货=更换商品"):
            self.assertIn(rule, prompt)
        self.assertIn("选项越界或语义不明必须 clarify", prompt)

        await self.run_turn("把东西退回去退钱", 'set slot postsale_type "退货"')
        prompt = self.generator.prompt_builder.build_prompt(self.tracker, self.domain, self.flows.flows)
        import json
        import re
        state = json.loads(re.findall(r"```json\n(.*?)\n```", prompt, re.S)[-1])
        self.assertEqual(state["current_step"]["requested_slot"], "postsale_type_confirmed")
        slots = {slot["name"]: slot for slot in state["slots"]}
        self.assertEqual(slots["postsale_type"]["value"], "退货")
        self.assertEqual(slots["postsale_type_confirmed"]["type"], "bool")
        self.assertIn("set slot postsale_type_confirmed true", prompt)
        self.assertIn("set slot postsale_type_confirmed false", prompt)
        self.assertNotIn("如果用户回复的是文字内容，直接作为槽位值", prompt)

    async def assert_rejected_returns_to_order_selection(self, expected_text):
        await self.run_turn("我要申请售后")
        responses = await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        self.assertEqual([response["text"] for response in responses], [
            expected_text, "请选择要申请售后的订单：",
        ])
        self.assertEqual(self.tracker.active_flow, "apply_postsale")
        self.assertIsNone(self.tracker.get_slot("order_id"))
        self.assertIs(self.tracker.get_slot("postsale_eligible"), False)
        frame = self.tracker.dialogue_stack.top_flow_frame()
        self.assertEqual(frame.step_id, "collect_order")
        self.assertEqual(frame.slot_to_collect, "order_id")
        # 模拟用户继续点击旧按钮、发送原因，不能恢复被拒绝的申请。
        await self.run_turn("/SetSlots(postsale_type=退货)")
        await self.run_turn("/SetSlots(postsale_reason=商品破损)")
        self.assertIsNone(self.tracker.get_slot("postsale_type"))
        self.assertIsNone(self.tracker.get_slot("postsale_reason"))
        self.apply.run.assert_not_awaited()

    async def test_expired_order_stops_before_asking_type(self):
        self.order.order_status = "已完成"
        self.order.order_status_.status_code = 500
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        await self.assert_rejected_returns_to_order_selection("抱歉，该订单已超过7天售后期限。")

    async def test_undelivered_order_stops_before_asking_type(self):
        self.order.order_status_.status_code = 320
        self.order.delivered_time = None
        await self.assert_rejected_returns_to_order_selection(
            "抱歉，该订单当前状态不支持售后申请。需要订单已签收后才能申请售后。",
        )

    async def test_missing_order_stops_before_asking_type(self):
        self.query.first.return_value = None
        await self.assert_rejected_returns_to_order_selection("未找到该订单。")

    async def test_database_error_stops_before_asking_type(self):
        self.query.first.side_effect = RuntimeError("模拟查询失败")
        with self.assertLogs("ecs_demo.actions.action_postsale", level="ERROR"):
            await self.assert_rejected_returns_to_order_selection("检查售后资格时出错，请稍后重试。")

    async def test_successful_flow_resets_eligibility_for_next_application(self):
        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        self.assertIs(self.tracker.get_slot("postsale_eligible"), True)
        await self.run_turn("/SetSlots(postsale_type=换货)")
        await self.run_turn("/SetSlots(postsale_reason=商品破损)")
        self.apply.run.assert_awaited_once()
        self.assertIsNone(self.tracker.active_flow)
        self.assertIs(self.tracker.get_slot("postsale_eligible"), False)

    async def test_reapply_after_submission_rechecks_orders_and_submits_another_order(self):
        self.ensemble = PolicyEnsemble([
            FlowPolicy(flows=self.flows),
            EnterpriseSearchPolicy(llm_client=self.client),
        ])
        self.order.order_id = "ord_demo_1001_04"
        self.order.receive_id = "receive_1001"
        self.order.order_detail = [SimpleNamespace(
            order_detail_id="detail_04", sku_name="机械键盘", sku_count=1,
            final_amount=Decimal("10.00"),
        )]
        other_order = deepcopy(self.order)
        other_order.order_id = "ord_demo_1001_06"
        other_order.order_detail[0].order_detail_id = "detail_06"
        self.query.order_by.return_value = self.query
        self.query.all.return_value = [self.order, other_order]
        self.ask_order.run.side_effect = ActionAskOrderId().run
        self.apply.run.side_effect = ActionApplyPostsale().run

        await self.run_turn("我要申请售后")
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_04)")
        await self.run_turn("/SetSlots(postsale_type=退款)")
        await self.run_turn("/SetSlots(postsale_reason=第一笔订单商品有破损)")

        self.assertIsNone(self.tracker.active_flow)
        self.assertIsNone(self.tracker.dialogue_stack.top())
        self.assertEqual(self.order.order_status, "售后中")
        self.session.commit.assert_called_once()

        responses = await self.run_turn("我要申请售后")

        self.assertEqual(self.tracker.active_flow, "apply_postsale")
        self.assertEqual(self.tracker.dialogue_stack.top_flow_frame().slot_to_collect, "order_id")
        for name in ("order_id", "postsale_type", "postsale_type_confirmed", "postsale_reason"):
            self.assertIsNone(self.tracker.get_slot(name))
        buttons = {button["payload"]: button for button in responses[0]["buttons"]}
        self.assertTrue(buttons["/SetSlots(order_id=ord_demo_1001_04)"]["disabled"])
        self.assertFalse(buttons["/SetSlots(order_id=ord_demo_1001_06)"].get("disabled", False))
        self.session.commit.assert_called_once()

        responses = await self.run_turn("ord_demo_1001_04", "set slot order_id ord_demo_1001_04")
        self.assertIn("进行中的售后", responses[0]["text"])
        self.assertIsNone(self.tracker.get_slot("order_id"))
        self.apply.run.assert_awaited_once()
        self.session.commit.assert_called_once()

        self.query.first.return_value = other_order
        await self.run_turn("/SetSlots(order_id=ord_demo_1001_06)")
        await self.run_turn("/SetSlots(postsale_type=换货)")
        await self.run_turn("/SetSlots(postsale_reason=第二笔订单颜色不对)")

        first, second = [call.args[0] for call in self.session.add.call_args_list]
        self.assertEqual((first.order_detail_id, first.postsale_type, first.postsale_reason),
                         ("detail_04", "退款", "第一笔订单商品有破损"))
        self.assertEqual((second.order_detail_id, second.postsale_type, second.postsale_reason),
                         ("detail_06", "换货", "第二笔订单颜色不对"))
        self.assertIsNone(second.refund_amount)
        self.assertEqual(self.session.commit.call_count, 2)
        self.assertEqual(other_order.order_status, "售后中")
        self.assertIsNone(self.tracker.active_flow)


if __name__ == "__main__":
    unittest.main()
