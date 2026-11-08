"""真实业务 Action + 隔离 SQLite；按数据库终态评分，不按成功文案评分。"""

from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from sqlalchemy import MetaData, create_engine, event
from sqlalchemy.orm import sessionmaker

import ecs_demo.actions as demo_actions
from ecs_demo.actions import db_table_class as tables
from ecs_demo.actions.action_logistics import ActionGetLogisticsCompanys, ActionGetLogisticsInfo
from ecs_demo.actions.action_order import ActionCancelOrder
from wj_ai.core.tracker import DialogueStateTracker


class IsolatedBusinessCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        self.addCleanup(self.engine.dispose)
        metadata = MetaData()
        for table in tables.Base.metadata.tables.values():
            copied = table.to_metadata(metadata)
            for index in copied.indexes:
                index.name = f"{copied.name}_{index.name}"
        selected = [tables.UserInfo.__table__, tables.Region.__table__, tables.ReceiveInfo.__table__,
                    tables.OrderStatus.__table__, tables.OrderInfo.__table__,
                    tables.OrderDetail.__table__, tables.Logistics.__table__, tables.t_order_logistics,
                    tables.LogisticsCompany.__table__]
        metadata.create_all(self.engine, tables=[metadata.tables[table.name] for table in selected])
        self.sessions = sessionmaker(self.engine)
        with self.sessions.begin() as session:
            session.add_all([
                tables.UserInfo(user_id="1001"), tables.UserInfo(user_id="1002"),
                tables.Region(province="测试省", city="测试市", district="测试区"),
                *[tables.ReceiveInfo(
                    receive_id=f"receive-{user}", user_id=user, receiver_name="测试收货人",
                    receiver_phone="13000000000", receive_province="测试省", receive_city="测试市",
                    receive_district="测试区", receive_street_address="测试地址",
                ) for user in ("1001", "1002")],
                tables.OrderStatus(order_status="待支付", status_code=300),
                tables.OrderStatus(order_status="待发货", status_code=310),
                tables.OrderStatus(order_status="已发货", status_code=320),
                tables.OrderStatus(order_status="已取消", status_code=999),
                tables.OrderInfo(order_id="order-a", user_id="1001", receive_id="receive-1001", order_status="待发货", create_time=datetime.now()),
                tables.OrderInfo(order_id="order-b", user_id="1002", receive_id="receive-1002", order_status="待发货", create_time=datetime.now()),
                tables.OrderInfo(order_id="order-no-log", user_id="1001", receive_id="receive-1001", order_status="已发货", create_time=datetime.now()),
                tables.LogisticsCompany(company_name="测试快递"),
            ])
            order = session.get(tables.OrderInfo, "order-a")
            order.logistics.append(tables.Logistics(
                logistics_id="log-a", create_time=datetime.now(), logistics_tracking="仓库发出\n运输途中",
            ))
        self.enterContext(patch.dict("sys.modules", {
            "actions": demo_actions, "actions.db": SimpleNamespace(SessionLocal=self.sessions),
            "actions.db_table_class": tables,
        }))
        self.tracker = DialogueStateTracker("harness-business")
        self.tracker.bind_user("1001")
        self.tracker.set_slot("order_id", "order-a")

    def order_state(self, order_id="order-a"):
        with self.sessions() as session:
            order = session.get(tables.OrderInfo, order_id)
            return order.order_status, order.complete_time


class CancellationChecks(IsolatedBusinessCase):
    async def test_owned_unshipped_order_is_cancelled_and_persisted(self):
        result = await ActionCancelOrder().run(self.tracker)
        self.assertIn("订单已取消", result.responses[0]["text"])
        status, completed_at = self.order_state()
        self.assertEqual(status, "已取消")
        self.assertIsNotNone(completed_at)

    async def test_owned_unpaid_order_is_cancelled_without_refund_promise(self):
        with self.sessions.begin() as session:
            session.get(tables.OrderInfo, "order-a").order_status = "待支付"
        result = await ActionCancelOrder().run(self.tracker)
        self.assertIn("订单已取消", result.responses[0]["text"])
        self.assertNotIn("退款", result.responses[0]["text"])
        status, completed_at = self.order_state()
        self.assertEqual(status, "已取消")
        self.assertIsNotNone(completed_at)

    async def test_another_users_order_is_never_cancelled(self):
        before = self.order_state("order-b")
        self.tracker.set_slot("order_id", "order-b")
        result = await ActionCancelOrder().run(self.tracker)
        self.assertIn("未找到", result.responses[0]["text"])
        self.assertEqual(self.order_state("order-b"), before)

    async def test_missing_order_selection_does_not_write(self):
        before = self.order_state()
        self.tracker.set_slot("order_id", None)
        result = await ActionCancelOrder().run(self.tracker)
        self.assertIn("重新操作", result.responses[0]["text"])
        self.assertEqual(self.order_state(), before)

    async def test_order_shipped_after_selection_cannot_be_cancelled(self):
        # 用户选单后、确认前，订单已发货。提交 Action 应重新核验业务状态。
        with self.sessions.begin() as session:
            session.get(tables.OrderInfo, "order-a").order_status = "已发货"
        before = self.order_state()
        result = await ActionCancelOrder().run(self.tracker)
        self.assertEqual(self.order_state(), before, "已发货订单被取消，提交前缺少状态复核")
        self.assertNotIn("订单已取消", "\n".join(item["text"] for item in result.responses))

    async def test_post_shipment_statuses_cannot_be_cancelled(self):
        for status, code in (("已签收", 330), ("售后中", 400), ("已完成", 500)):
            with self.subTest(status=status):
                with self.sessions.begin() as session:
                    session.add(tables.OrderStatus(order_status=status, status_code=code))
                    order = session.get(tables.OrderInfo, "order-a")
                    order.order_status = status
                    if status == "已完成":
                        order.complete_time = datetime(2026, 1, 1)
                before = self.order_state()
                result = await ActionCancelOrder().run(self.tracker)
                self.assertEqual(self.order_state(), before)
                self.assertIn("无法取消", result.responses[0]["text"])

    async def test_repeated_cancellation_does_not_change_completion_time(self):
        await ActionCancelOrder().run(self.tracker)
        before = self.order_state()
        self.assertEqual(before[0], "已取消")
        self.assertIsNotNone(before[1])
        result = await ActionCancelOrder().run(self.tracker)
        self.assertEqual(self.order_state(), before)
        self.assertIn("无法取消", result.responses[0]["text"])

    async def test_order_shipped_between_read_and_write_cannot_be_cancelled(self):
        shipped = False

        def ship_before_cancellation(connection, cursor, statement, parameters, context, executemany):
            nonlocal shipped
            if shipped or not context.isupdate:
                return
            shipped = True
            # 在取消 UPDATE 执行前提交发货，模拟读取与写入之间的状态变化。
            with self.sessions.begin() as session:
                session.get(tables.OrderInfo, "order-a").order_status = "已发货"

        event.listen(self.engine, "before_cursor_execute", ship_before_cancellation)
        self.addCleanup(event.remove, self.engine, "before_cursor_execute", ship_before_cancellation)
        result = await ActionCancelOrder().run(self.tracker)
        self.assertTrue(shipped, "没有触发读取与写入之间的状态变化")
        self.assertEqual(self.order_state(), ("已发货", None))
        self.assertIn("无法取消", result.responses[0]["text"])
        self.assertNotIn("订单已取消", "\n".join(item["text"] for item in result.responses))


class LogisticsChecks(IsolatedBusinessCase):
    async def test_supported_company_names_come_from_database(self):
        result = await ActionGetLogisticsCompanys().run(self.tracker)
        self.assertIn("测试快递", result.responses[0]["text"])

    async def test_logistics_matches_owned_order_and_updates_slot(self):
        before = self.order_state()
        result = await ActionGetLogisticsInfo().run(self.tracker)
        text = result.responses[0]["text"]
        for value in ("order-a", "log-a", "仓库发出", "运输途中"):
            self.assertIn(value, text)
        self.assertEqual(self.tracker.get_slot("logistics_id"), "log-a")
        self.assertEqual(self.order_state(), before)

    async def test_another_user_cannot_query_order_logistics(self):
        self.tracker.bind_user("1002")
        result = await ActionGetLogisticsInfo().run(self.tracker)
        self.assertIn("未找到", result.responses[0]["text"])
        self.assertNotIn("log-a", result.responses[0]["text"])
        self.assertIsNone(self.tracker.get_slot("logistics_id"))

    async def test_order_without_logistics_returns_explicit_absence(self):
        self.tracker.set_slot("order_id", "order-no-log")
        result = await ActionGetLogisticsInfo().run(self.tracker)
        self.assertIn("暂无物流信息", result.responses[0]["text"])

    async def test_database_failure_does_not_fabricate_tracking(self):
        with patch.dict("sys.modules", {"actions.db": SimpleNamespace(SessionLocal=Mock(side_effect=RuntimeError("fixture failure")))}):
            result = await ActionGetLogisticsInfo().run(self.tracker)
        self.assertIn("出错", result.responses[0]["text"])
        self.assertNotIn("log-a", result.responses[0]["text"])
