"""提交前必须重新核验售后条件，不能依赖旧会话里的资格结果。"""

from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import ecs_demo.actions as demo_actions
from ecs_demo.actions import db_table_class
from ecs_demo.actions.action_postsale import ActionApplyPostsale
from wj_ai.core.tracker import DialogueStateTracker


class PostsaleSubmissionEligibilityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tracker = DialogueStateTracker(sender_id="postsale-eligibility")
        for name, value in {
            "user_id": "1001", "order_id": "order-test",
            "postsale_type": "退货", "postsale_reason": "商品破损",
            "postsale_eligible": True,
        }.items():
            self.tracker.set_slot(name, value)
        self.order = SimpleNamespace(
            order_status="已签收", order_status_=SimpleNamespace(status_code=330),
            create_time=datetime.now(), delivered_time=datetime.now(), receive_id="receive-test",
            order_detail=[SimpleNamespace(order_detail_id="detail-test", final_amount=Decimal("10.00"))],
        )
        db = SimpleNamespace(SessionLocal=MagicMock())
        self.session = db.SessionLocal.return_value.__enter__.return_value
        query = self.session.query.return_value
        query.join.return_value = query
        query.options.return_value = query
        query.filter.return_value = query
        query.filter_by.return_value = query
        query.first.return_value = self.order
        self.enterContext(patch.dict("sys.modules", {
            "actions": demo_actions, "actions.db": db,
            "actions.db_table_class": db_table_class,
        }))

    async def test_expired_order_is_not_saved_even_with_stale_eligible_flag(self):
        self.order.delivered_time = datetime.now() - timedelta(days=30)
        result = await ActionApplyPostsale().run(self.tracker)
        self.assertEqual([response["text"] for response in result.responses], [
            "抱歉，该订单已超过7天售后期限。",
        ])
        self.session.add.assert_not_called()
        self.session.commit.assert_not_called()
        self.assertEqual(self.order.order_status, "已签收")

    async def test_status_change_before_submission_prevents_saving(self):
        self.order.order_status_.status_code = 320
        result = await ActionApplyPostsale().run(self.tracker)
        self.assertIn("当前状态不支持售后申请", result.responses[0]["text"])
        self.session.add.assert_not_called()
        self.session.commit.assert_not_called()

    async def test_order_with_ongoing_postsale_cannot_create_another_application(self):
        self.order.order_status = "售后中"
        result = await ActionApplyPostsale().run(self.tracker)
        self.assertIn("已有进行中的售后", result.responses[0]["text"])
        self.session.add.assert_not_called()
        self.session.commit.assert_not_called()

    async def test_eligible_order_still_creates_application(self):
        result = await ActionApplyPostsale().run(self.tracker)
        self.assertIn("申请已提交", result.responses[0]["text"])
        self.session.add.assert_called_once()
        self.session.commit.assert_called_once()
        self.assertEqual(self.order.order_status, "售后中")

    async def test_exchange_saves_exchange_status_without_a_refund(self):
        self.tracker.set_slot("postsale_type", "换货")
        result = await ActionApplyPostsale().run(self.tracker)
        self.assertIn("您的换货申请已提交", result.responses[0]["text"])
        postsale = self.session.add.call_args.args[0]
        self.assertEqual(postsale.postsale_type, "换货")
        self.assertEqual(postsale.postsale_status, "换货待审核")
        self.assertIsNone(postsale.refund_amount)
        self.session.commit.assert_called_once()

    async def test_invalid_or_legacy_raw_types_never_create_applications(self):
        for value in ("3", 3, "99", "维修"):
            with self.subTest(value=value):
                self.tracker.set_slot("postsale_type", value)
                result = await ActionApplyPostsale().run(self.tracker)
                self.assertIn("售后类型无效", result.responses[0]["text"])
                self.session.query.assert_not_called()
                self.session.add.assert_not_called()
                self.session.commit.assert_not_called()
                self.assertEqual(self.order.order_status, "已签收")


if __name__ == "__main__":
    unittest.main()
