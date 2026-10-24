"""不连接数据库的造数业务校验，覆盖金额、时序和售后分支。"""

from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import sys
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen_data import Catalog, DemoGenerator, order_errors
from init_db import POSTSALE_STATUSES, POSTSALE_REASONS, REGIONS, SKUS
from actions.db_table_class import (
    LogisticsComplaint, Postsale, PostsaleReason, PostsaleStatus, Region, SkuInfo, UserInfo,
)


NOW = datetime(2026, 10, 23, 15, 0, 0)


def catalog(legacy=False):
    statuses = POSTSALE_STATUSES
    if legacy:
        statuses = [
            ("退款待审核", 1, 0, 0, 100),
            ("审核中", 1, 1, 1, 410),
            ("退货待审核", 0, 1, 0, 410),
            ("退款中", 1, 0, 0, 420),
            ("换货待审核", 0, 0, 1, 420),
            ("退货中", 0, 1, 0, 430),
            ("换退货", 0, 0, 1, 441),
            ("换发货", 0, 0, 1, 442),
            ("审核未通过", 1, 1, 1, 910),
            ("已退款", 1, 0, 0, 920),
            ("已退货", 0, 1, 0, 930),
            ("已换货", 0, 0, 1, 940),
        ]
    return Catalog(
        regions=[Region(province=p, city=c, district=d) for p, c, d in REGIONS],
        skus=[SkuInfo(sku_id=key, sku_name=name, sku_price=price, sku_category=category, sku_count=count)
              for key, name, price, category, count in SKUS],
        postsale_statuses=[PostsaleStatus(postsale_status=name, is_refund=refund, is_return=returned,
                                         is_exchange=exchange, status_code=code)
                           for name, refund, returned, exchange, code in statuses],
        reasons=[PostsaleReason(postsale_reason=reason, product_category=category) for reason, category in POSTSALE_REASONS],
        companies=["顺丰", "京东物流"],
        complaints=[LogisticsComplaint(logistics_status="运输中", logistics_complaint="运输途中长时间停留不动"),
                    LogisticsComplaint(logistics_status="已签收", logistics_complaint="未经授权代签")],
    )


class DemoDataTests(unittest.TestCase):
    def make_user(self, generator, user_id="1001"):
        user = UserInfo(user_id=user_id)
        generator.fill_profile(user)
        return user, generator.addresses(user)

    def test_complete_user_graphs_and_all_statuses(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                generator = DemoGenerator(catalog(legacy), now=NOW)
                covered = set()
                categories = set()
                for number in range(1001, 1111):
                    user, addresses = self.make_user(generator, str(number))
                    self.assertTrue(1 <= len(addresses) <= 3)
                    for index in range(10):
                        order = generator.order(user, addresses, index)
                        self.assertEqual(order_errors(order, NOW), [])
                        self.assertLess(user.register_time, order.create_time)
                        for detail in order.order_detail:
                            for case in detail.postsale:
                                covered.add(case.postsale_status)
                                categories.update(item.logistics_category for item in case.logistics)
                self.assertEqual(covered, {status.postsale_status for status in generator.catalog.postsale_statuses})
                self.assertEqual(categories, {"退货", "换货退货", "换货发货"})

    def test_generated_values_are_repeatable(self):
        snapshots = []
        for _ in range(2):
            generator = DemoGenerator(catalog(), seed=123, now=NOW)
            user, addresses = self.make_user(generator)
            order = generator.order(user, addresses, 3)
            snapshots.append((user.user_name, user.phone, addresses[0].receive_street_address,
                              order.order_id, order.create_time, order.logistics[0].logistics_tracking,
                              [(line.sku_id, line.sku_count, line.final_amount) for line in order.order_detail]))
        self.assertEqual(*snapshots)

    def test_amount_mismatch_is_rejected(self):
        generator = DemoGenerator(catalog(), now=NOW)
        user, addresses = self.make_user(generator)
        order = generator.order(user, addresses, 0)
        order.order_detail[0].final_amount += Decimal("0.01")
        self.assertTrue(any("金额无法对账" in error for error in order_errors(order, NOW)))

    def test_other_users_address_is_rejected(self):
        generator = DemoGenerator(catalog(), now=NOW)
        user, addresses = self.make_user(generator)
        order = generator.order(user, addresses, 0)
        order.receive.user_id = "somebody-else"
        self.assertTrue(any("地址属于其他用户" in error for error in order_errors(order, NOW)))

    def test_future_or_reversed_timestamps_are_rejected(self):
        generator = DemoGenerator(catalog(), now=NOW)
        user, addresses = self.make_user(generator)
        order = generator.order(user, addresses, 1)
        order.payment_time = NOW + timedelta(days=1)
        self.assertTrue(any("时间倒序或位于未来" in error for error in order_errors(order, NOW)))

    def test_complaints_belong_to_the_order_owner(self):
        generator = DemoGenerator(catalog(), now=NOW)
        count = 0
        for number in range(1001, 1013):
            user, addresses = self.make_user(generator, str(number))
            for index in range(10):
                order = generator.order(user, addresses, index)
                complaint = generator.complaint(order, index, count + 1)
                if complaint:
                    count += 1
                    self.assertEqual(complaint.user_id, user.user_id)
                    self.assertEqual(complaint.logistics_id, order.logistics[0].logistics_id)
                    self.assertLessEqual(order.logistics[0].create_time, complaint.complaint_time)
                    self.assertLessEqual(complaint.complaint_time, NOW)
        self.assertGreater(count, 0)

    def test_exchange_null_refund_survives_server_default(self):
        # 只创建售后表来验证 NULL/默认值的持久化；完整关联由对象图和 MySQL 校验覆盖。
        engine = create_engine("sqlite://")
        try:
            Postsale.__table__.create(engine)
            with Session(engine) as session, session.begin():
                session.add(Postsale(
                    postsale_id="exchange-null-test", create_time=NOW,
                    order_detail_id="detail", postsale_reason="商品质量问题",
                    postsale_status="换货待审核", receive_id="address",
                    postsale_type="换货", refund_amount=None,
                ))
            with Session(engine) as session:
                self.assertIsNone(session.get(Postsale, "exchange-null-test").refund_amount)
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
