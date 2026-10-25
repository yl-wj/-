"""使用实际消息处理图和隔离数据库验证修改收货信息的多轮对话。"""

from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import MetaData, create_engine, func, select
from sqlalchemy.orm import sessionmaker

import ecs_demo.actions as demo_actions
from ecs_demo.actions import db_table_class as tables
from wj_ai.agent.actions import get_action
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
ORDER_ID = "order-receive-test"
OLD_RECEIVE_ID = "receive-original"


class OrderReceiveModificationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        self.addCleanup(self.engine.dispose)
        # MySQL 的索引名在表内唯一，SQLite 要求数据库内唯一；只改测试副本。
        metadata = MetaData()
        for table in tables.Base.metadata.tables.values():
            copied = table.to_metadata(metadata)
            for index in copied.indexes:
                index.name = f"{copied.name}_{index.name}"
        metadata.create_all(self.engine, tables=[metadata.tables[table.name] for table in [
            tables.UserInfo.__table__, tables.Region.__table__,
            tables.ReceiveInfo.__table__, tables.OrderStatus.__table__,
            tables.OrderInfo.__table__, tables.OrderDetail.__table__,
            tables.Logistics.__table__, tables.t_order_logistics,
        ]])
        # 与 actions/db.py 一致，保留提交后对象过期的默认行为。
        self.session_factory = sessionmaker(self.engine, autocommit=False, autoflush=False)
        with self.session_factory.begin() as session:
            session.add_all([
                tables.UserInfo(user_id="1001"),
                tables.Region(province="广东省", city="深圳市", district="南山区"),
                tables.Region(province="浙江省", city="杭州市", district="西湖区"),
                tables.OrderStatus(order_status="待发货", status_code=310),
                tables.ReceiveInfo(
                    receive_id=OLD_RECEIVE_ID, user_id="1001",
                    receiver_name="原收货人", receiver_phone="13000000000",
                    receive_province="广东省", receive_city="深圳市",
                    receive_district="南山区", receive_street_address="原地址1号",
                ),
                tables.OrderInfo(
                    order_id=ORDER_ID, user_id="1001", receive_id=OLD_RECEIVE_ID,
                    order_status="待发货", create_time=datetime.now(),
                ),
            ])

        self.enterContext(patch.dict("sys.modules", {
            "actions": demo_actions,
            "actions.db": SimpleNamespace(SessionLocal=self.session_factory),
            "actions.db_table_class": tables,
        }))
        custom_actions = {
            cls().name: cls() for cls in (
                demo_actions.ActionAskOrderId, demo_actions.ActionGetOrderDetail,
                demo_actions.ActionAskReceiveId, demo_actions.ActionAskReceiveProvince,
                demo_actions.ActionAskReceiveCity, demo_actions.ActionAskReceiveDistrict,
                demo_actions.ActionAskSetReceiveInfo,
            )
        }
        self.enterContext(patch(
            "wj_ai.agent.graph.nodes.action.get_action",
            side_effect=lambda name: custom_actions.get(name) or get_action(name),
        ))
        self.domain = Domain.load(PROJECT / "domain")
        self.flows = FlowLoader().load(PROJECT / "data" / "flows")
        self.tracker = DialogueStateTracker(
            sender_id="receive-modification-test", slots=deepcopy(self.domain.slots),
        )
        self.graph = build_message_processing_graph()
        self.processor = CommandProcessor(domain=self.domain, flows=self.flows.flows)
        self.ensemble = PolicyEnsemble([FlowPolicy(flows=self.flows)])
        self.client = SimpleNamespace(complete=AsyncMock())
        self.generator = LLMCommandGenerator(llm_client=self.client)

    async def run_turn(self, message, command="start flow modify_order_receive_info"):
        self.client.complete.return_value = SimpleNamespace(
            content=command, model="test", usage={}, latency=0,
        )
        result = await self.graph.ainvoke(create_initial_state(
            tracker=self.tracker, input_message=message,
            domain=self.domain, flows=self.flows,
            command_generator=self.generator, command_processor=self.processor,
            policy_ensemble=self.ensemble,
        ))
        self.assertIsNone(result.get("error"))
        # 每轮都经过 JSON 持久化，确保分支里的步骤可以跨请求恢复。
        self.tracker = DialogueStateTracker.from_dict(
            json.loads(json.dumps(result["tracker"].to_dict(), ensure_ascii=False)),
            domain_slots=self.domain.slots,
        )
        return result["final_responses"]

    async def click(self, responses, title):
        buttons = [button for response in responses for button in response.get("buttons", [])]
        button = next((button for button in buttons if button["title"] == title), None)
        self.assertIsNotNone(button, (title, responses))
        return await self.run_turn(button["payload"])

    def assert_collecting(self, slot, responses, prompt):
        self.assertEqual(len(responses), 1, responses)
        self.assertEqual(responses[0]["text"], prompt)
        frame = self.tracker.dialogue_stack.top_flow_frame()
        self.assertIsNotNone(frame, responses)
        self.assertEqual(frame.slot_to_collect, slot)
        self.assertIsNone(self.tracker.get_slot(slot))

    def assert_order_unchanged(self):
        with self.session_factory() as session:
            self.assertEqual(session.get(tables.OrderInfo, ORDER_ID).receive_id, OLD_RECEIVE_ID)
            self.assertEqual(session.scalar(select(func.count()).select_from(tables.ReceiveInfo)), 1)

    async def test_another_user_cannot_read_order_or_change_its_address(self):
        self.tracker.bind_user('1002')
        self.tracker.set_slot('order_id', ORDER_ID)
        detail = await demo_actions.ActionGetOrderDetail().run(self.tracker)
        self.assertEqual(detail.responses[0]['text'], '未找到该订单，请检查订单号是否正确。')
        self.tracker.set_slot('receive_id', OLD_RECEIVE_ID)
        self.tracker.set_slot('set_receive_info', True)
        result = await demo_actions.ActionAskSetReceiveInfo().run(self.tracker)
        self.assertEqual(result.responses[0]['text'], '未找到收货信息，请重新选择。')
        self.assert_order_unchanged()

    async def test_order_detail_returns_exact_serializable_card_without_changing_database(self):
        with self.session_factory.begin() as session:
            order = session.get(tables.OrderInfo, ORDER_ID)
            for index, amount in enumerate(("0.10", "0.20")):
                order.order_detail.append(tables.OrderDetail(
                    order_detail_id=f"detail-{index}", sku_id=f"sku-{index}",
                    sku_name=f"测试商品{index}", sku_count=1,
                    total_amount=Decimal(amount), discount_amount=Decimal("0.00"),
                    final_amount=Decimal(amount),
                ))
            order.logistics.extend([
                tables.Logistics(logistics_id="older", create_time=datetime(2026, 10, 20), logistics_tracking="旧物流"),
                tables.Logistics(logistics_id="latest", create_time=datetime(2026, 10, 21), logistics_tracking="已发货\n最新配送动态"),
            ])
        self.tracker.set_slot("order_id", ORDER_ID)
        result = await demo_actions.ActionGetOrderDetail().run(self.tracker)
        self.assertEqual(len(result.responses), 1)
        response = json.loads(json.dumps(result.responses[0], ensure_ascii=False))
        self.assertEqual(response["custom"]["type"], "order_detail")
        card = response["custom"]["order"]
        self.assertEqual(card["id"], ORDER_ID)
        self.assertEqual(card["paid_amount"], "0.30")
        self.assertEqual(card["total_amount"], "0.30")
        self.assertEqual(len(card["items"]), 2)
        self.assertEqual(card["items"][0]["quantity"], 1)
        self.assertEqual(card["recipient"]["name"], "原收货人")
        self.assertIn("原地址1号", card["recipient"]["address"])
        self.assertEqual(card["logistics"], "最新配送动态")
        self.assertIn("created", card["times"])
        self.assertIn("订单ID", response["text"])
        self.assertFalse(response["metadata"]["rephrase"])
        self.assert_order_unchanged()

    async def enter_modification(self):
        responses = await self.run_turn("我要修改收货信息")
        responses = await self.click(responses, "确认")
        responses = await self.click(responses, "修改并新建收货信息")
        self.assert_collecting("modify_content", responses, "请选择要修改的内容")
        return responses

    async def test_address_is_collected_and_saved_only_after_confirmation(self):
        responses = await self.enter_modification()
        responses = await self.click(responses, "收货地址")
        self.assert_collecting("receive_province", responses, "请选择省份")
        responses = await self.click(responses, "浙江省")
        self.assert_collecting("receive_city", responses, "请选择城市")
        responses = await self.click(responses, "杭州市")
        self.assert_collecting("receive_district", responses, "请选择城区")
        responses = await self.click(responses, "西湖区")
        self.assert_collecting("receive_street_address", responses, "请输入收货街道地址")
        responses = await self.run_turn(
            "新地址88号", 'set slot receive_street_address "新地址88号"',
        )
        self.assert_collecting("if_modify_continue", responses, "是否继续修改其他信息？")
        self.assert_order_unchanged()
        responses = await self.click(responses, "否")
        text = "\n".join(response["text"] for response in responses)
        for value in ("原收货人", "13000000000", "浙江省", "杭州市", "西湖区", "新地址88号"):
            self.assertIn(value, text)
        self.assert_order_unchanged()
        responses = await self.click(responses, "确认")
        self.assertEqual([response["text"] for response in responses], ["订单收货信息已修改"])
        self.assertIsNone(self.tracker.active_flow)
        with self.session_factory() as session:
            order = session.get(tables.OrderInfo, ORDER_ID)
            self.assertNotEqual(order.receive_id, OLD_RECEIVE_ID)
            self.assertEqual(order.receive.receive_street_address, "新地址88号")
            self.assertEqual(order.receive.receive_province, "浙江省")
            self.assertEqual(order.receive.receiver_name, "原收货人")
            self.assertEqual(session.get(tables.ReceiveInfo, OLD_RECEIVE_ID).receive_street_address, "原地址1号")

    async def confirm_name_modification(self, name):
        responses = await self.enter_modification()
        responses = await self.click(responses, "收货人姓名")
        responses = await self.run_turn(name, f'set slot receiver_name "{name}"')
        return await self.click(responses, "否")

    async def test_reusing_matching_address_does_not_report_failure_after_commit(self):
        responses = await self.confirm_name_modification("原收货人")
        responses = await self.click(responses, "确认")
        self.assertEqual([response["text"] for response in responses], [
            "此收货信息已存在，将不再重复添加", "订单收货信息已修改",
        ])
        self.assertIsNone(self.tracker.active_flow)
        self.assert_order_unchanged()

    async def test_existing_address_selection_saves_successfully(self):
        responses = await self.run_turn("我要修改收货信息")
        responses = await self.click(responses, "确认")
        buttons = [button for response in responses for button in response.get("buttons", [])]
        payload = f"/SetSlots(receive_id={OLD_RECEIVE_ID})"
        self.assertIn(payload, [button["payload"] for button in buttons])
        responses = await self.run_turn(payload)
        responses = await self.click(responses, "确认")
        self.assertEqual([response["text"] for response in responses], ["订单收货信息已修改"])
        self.assert_order_unchanged()

    async def test_commit_failure_returns_only_failure_and_rolls_back(self):
        responses = await self.confirm_name_modification("新收货人")
        with self.assertLogs("ecs_demo.actions.action_order", level="ERROR"):
            with patch("sqlalchemy.orm.Session.commit", side_effect=RuntimeError("模拟提交失败")):
                responses = await self.click(responses, "确认")
        self.assertEqual([response["text"] for response in responses], ["修改失败，请稍后重试。"])
        self.assert_order_unchanged()

    async def test_selecting_name_asks_for_new_name(self):
        responses = await self.enter_modification()
        responses = await self.click(responses, "收货人姓名")
        self.assert_collecting("receiver_name", responses, "请输入收货人姓名")
        responses = await self.run_turn("新收货人", 'set slot receiver_name "新收货人"')
        self.assert_collecting("if_modify_continue", responses, "是否继续修改其他信息？")
        self.assertEqual(self.tracker.get_slot("receiver_name"), "新收货人")
        self.assert_order_unchanged()

    async def test_selecting_phone_asks_for_new_phone(self):
        responses = await self.enter_modification()
        responses = await self.click(responses, "收货人电话")
        self.assert_collecting("receiver_phone", responses, "请输入收货人电话")
        responses = await self.run_turn("13100000000", 'set slot receiver_phone "13100000000"')
        self.assert_collecting("if_modify_continue", responses, "是否继续修改其他信息？")
        self.assertEqual(self.tracker.get_slot("receiver_phone"), "13100000000")
        self.assert_order_unchanged()

    async def test_continue_modifying_another_field_then_cancel_confirmation(self):
        responses = await self.enter_modification()
        responses = await self.click(responses, "收货人姓名")
        responses = await self.run_turn("新收货人", 'set slot receiver_name "新收货人"')
        responses = await self.click(responses, "是")
        self.assert_collecting("modify_content", responses, "请选择要修改的内容")
        self.assertEqual(self.tracker.get_slot("receive_id"), "modified")
        responses = await self.click(responses, "收货人电话")
        self.assert_collecting("receiver_phone", responses, "请输入收货人电话")
        responses = await self.run_turn("13100000000", 'set slot receiver_phone "13100000000"')
        responses = await self.click(responses, "否")
        text = "\n".join(response["text"] for response in responses)
        for value in ("新收货人", "13100000000", "原地址1号"):
            self.assertIn(value, text)
        await self.click(responses, "取消")
        self.assertIsNone(self.tracker.active_flow)
        self.assert_order_unchanged()

    async def test_cancel_modification_before_entering_new_information(self):
        responses = await self.enter_modification()
        await self.click(responses, "取消")
        self.assertIsNone(self.tracker.active_flow)
        self.assert_order_unchanged()


if __name__ == "__main__":
    unittest.main()
