# -*- coding: utf-8 -*-
"""生成可直接用于客服联调的电商数据，默认保留已有记录。

    python gen_data.py --start-user-id 1011 --users 100 --include-existing-users
    python gen_data.py --validate-only

同一用户的模拟地址、订单使用固定 ID，重复执行不会重复造单，也不会覆盖
用户在联调过程中修改的订单。每次写入前备份数据库，交易数据在一个事务中提交。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import random

from dotenv import load_dotenv
from faker import Faker
from sqlalchemy import and_, create_engine, func, inspect, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, selectinload

from actions.db_table_class import (
    Base, Logistics, LogisticsCompany, LogisticsComplaint,
    LogisticsComplaintsRecord, OrderDetail, OrderInfo, OrderStatus, Postsale,
    PostsaleReason, PostsaleStatus, ProductCategory, ReceiveInfo, Region,
    SkuInfo, UserInfo,
)
from init_db import (
    LOGISTICS_COMPANIES, LOGISTICS_COMPLAINTS, ORDER_STATUSES,
    POSTSALE_REASONS, POSTSALE_STATUSES, PRODUCT_CATEGORIES, REGIONS, SKUS,
    create_tables,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ".sample-data"
CENT = Decimal("0.01")
KINDS = ("退款", "退货", "换货")
SCENARIOS = (
    "待支付", "待发货", "已发货", "已签收", "售后中",
    "近期完成", "已取消", "历史完成", "售后中", "售后完成",
)


def database_engine():
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("MYSQL_PASSWORD"):
        raise ValueError("未读取到 MYSQL_PASSWORD，请检查 ecs_demo/.env")
    url = URL.create(
        "mysql+pymysql",
        username=os.getenv("MYSQL_USER", "root"),
        password=os.environ["MYSQL_PASSWORD"],
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DB", "ecs"),
        query={"charset": "utf8mb4"},
    )
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 10})


def table_counts(session: Session) -> dict[str, int]:
    return {
        table.name: session.scalar(select(func.count()).select_from(table))
        for table in Base.metadata.sorted_tables
    }


def backup_database(engine, directory: Path = OUTPUT_DIR / "backups") -> Path:
    """备份全部原始表结构和记录；不在备份中保存数据库连接凭据。"""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"ecs-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    backup = {"created_at": datetime.now().isoformat(), "schema": {}, "tables": {}}
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        with connection.begin():
            for name in inspect(connection).get_table_names():
                quoted = engine.dialect.identifier_preparer.quote(name)
                backup["schema"][name] = connection.exec_driver_sql(
                    f"SHOW CREATE TABLE {quoted}"
                ).one()[1]
                backup["tables"][name] = [
                    dict(row) for row in connection.exec_driver_sql(
                        f"SELECT * FROM {quoted}"
                    ).mappings()
                ]
    destination.write_text(json.dumps(backup, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return destination


def add_missing(session: Session, model, key, **values) -> None:
    if session.get(model, key) is None:
        session.add(model(**values))


def ensure_reference_data(session: Session) -> None:
    """复用已有商品/地区体系，只补齐空字典及业务 Action 所需状态。"""
    if not session.scalar(select(func.count()).select_from(Region)):
        session.add_all(Region(province=p, city=c, district=d) for p, c, d in REGIONS)
    if not session.scalar(select(func.count()).select_from(ProductCategory)):
        session.add_all(ProductCategory(product_category=name) for name in PRODUCT_CATEGORIES)
    session.flush()
    if not session.scalar(select(func.count()).select_from(SkuInfo)):
        for sku_id, name, price, category, stock in SKUS:
            add_missing(session, ProductCategory, category, product_category=category)
            session.flush()
            session.add(SkuInfo(sku_id=sku_id, sku_name=name, sku_price=price,
                                sku_category=category, sku_count=stock))
    for name, code in ORDER_STATUSES:
        add_missing(session, OrderStatus, name, order_status=name, status_code=code)

    statuses = POSTSALE_STATUSES
    if session.scalar(select(func.count()).select_from(PostsaleStatus)):
        # action_postsale.py 提交申请时使用这三个名字；兼容旧字典中的“审核中”等状态。
        statuses = [row for row in statuses if row[0].endswith("待审核")]
    for name, refund, returned, exchange, code in statuses:
        add_missing(session, PostsaleStatus, name, postsale_status=name,
                    is_refund=refund, is_return=returned, is_exchange=exchange, status_code=code)

    categories = set(session.scalars(select(ProductCategory.product_category)))
    for reason, category in POSTSALE_REASONS:
        if category is None or category in categories:
            add_missing(session, PostsaleReason, reason, postsale_reason=reason, product_category=category)
    if not session.scalar(select(func.count()).select_from(LogisticsCompany)):
        session.add_all(LogisticsCompany(company_name=name) for name in LOGISTICS_COMPANIES)
    for status, complaint in LOGISTICS_COMPLAINTS:
        add_missing(session, LogisticsComplaint, (status, complaint),
                    logistics_status=status, logistics_complaint=complaint)
    session.flush()


@dataclass
class Catalog:
    regions: list[Region]
    skus: list[SkuInfo]
    postsale_statuses: list[PostsaleStatus]
    reasons: list[PostsaleReason]
    companies: list[str]
    complaints: list[LogisticsComplaint]

    @classmethod
    def load(cls, session: Session) -> "Catalog":
        return cls(
            list(session.scalars(select(Region).order_by(Region.province, Region.city, Region.district))),
            list(session.scalars(select(SkuInfo).order_by(SkuInfo.sku_id))),
            list(session.scalars(select(PostsaleStatus).order_by(PostsaleStatus.status_code, PostsaleStatus.postsale_status))),
            list(session.scalars(select(PostsaleReason).order_by(PostsaleReason.postsale_reason))),
            list(session.scalars(select(LogisticsCompany.company_name).order_by(LogisticsCompany.company_name))),
            list(session.scalars(select(LogisticsComplaint).order_by(LogisticsComplaint.logistics_status, LogisticsComplaint.logistics_complaint))),
        )


class DemoGenerator:
    """只构建对象，不查询数据库；一次加载字典后生成完整的关联对象图。"""

    def __init__(self, catalog: Catalog, seed: int = 42, now: datetime | None = None):
        self.catalog = catalog
        self.seed = seed
        self.now = (now or datetime.now()).replace(microsecond=0)

    def rng(self, key: str) -> random.Random:
        return random.Random(f"{self.seed}:{key}")

    @staticmethod
    def user_number(user_id: str) -> int:
        if user_id.isdigit():
            return int(user_id)
        return int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16)

    @staticmethod
    def token(user_id: str) -> str:
        return user_id if user_id.isdigit() else hashlib.sha256(user_id.encode()).hexdigest()[:12]

    def fill_profile(self, user: UserInfo) -> None:
        rng = self.rng(f"profile:{user.user_id}")
        fake = Faker("zh_CN")
        fake.seed_instance(rng.randrange(2**32))
        profile = {
            "user_name": fake.name(), "phone": fake.phone_number(),
            "email": f"user{self.token(user.user_id)}@example.com",
            "gender": rng.choice(["男", "女", "未设置"]),
            "register_time": self.now - timedelta(days=rng.randint(150, 900)),
            "last_login_time": self.now - timedelta(minutes=rng.randint(5, 7 * 24 * 60)),
            "member_level": rng.choices(["普通会员", "银卡会员", "金卡会员", "钻石会员"], [55, 25, 15, 5])[0],
            "user_status": "正常",
        }
        for key, value in profile.items():
            if getattr(user, key) is None:
                setattr(user, key, value)

    def addresses(self, user: UserInfo) -> list[ReceiveInfo]:
        rng = self.rng(f"address:{user.user_id}")
        fake = Faker("zh_CN")
        fake.seed_instance(rng.randrange(2**32))
        home = rng.choice(self.catalog.regions)
        addresses = []
        for index in range(rng.choices([1, 2, 3], [45, 40, 15])[0]):
            region = home if index < 2 else rng.choice(self.catalog.regions)
            addresses.append(ReceiveInfo(
                receive_id=f"rec_demo_{self.token(user.user_id)}_{index + 1:02}",
                user_id=user.user_id,
                receiver_name=user.user_name if index < 2 else fake.name(),
                receiver_phone=user.phone if index < 2 else fake.phone_number(),
                receive_province=region.province, receive_city=region.city,
                receive_district=region.district,
                receive_street_address=f"{fake.street_name()}{rng.randint(1, 388)}号{rng.randint(1, 20)}栋{rng.randint(101, 1808)}室",
            ))
        return addresses

    def logistics(self, logistics_id: str, start: datetime, address: ReceiveInfo,
                  delivered: bool, category: str | None, rng: random.Random,
                  delivered_at: datetime | None = None) -> Logistics:
        destination = address.receive_city + address.receive_district
        warehouse = rng.choice(["浙江省杭州市华东仓", "广东省广州市华南仓", "河北省廊坊市华北仓"])
        origin, target = (destination, warehouse) if category in ("退货", "换货退货") else (warehouse, destination)
        end = delivered_at or min(start + timedelta(hours=rng.randint(12, 42)), self.now - timedelta(minutes=15))
        if end <= start or end > self.now:
            raise ValueError(f"物流时间范围异常：{logistics_id}")
        events = [
            f"{origin} 已揽收", f"离开{origin}，运输中",
            f"到达{target}分拨中心，运输中", f"{target} 派送中", f"{target} 已签收",
        ]
        if not delivered:
            events = events[:rng.randint(2, 4)]
        company = rng.choice(self.catalog.companies)
        number = hashlib.sha256(logistics_id.encode()).hexdigest()
        waybill = str(int(number[:12], 16)).zfill(15)
        tracking = [f"{company} 运单号：{waybill}"]
        for index, event in enumerate(events):
            event_time = start + (end - start) * index / (len(events) - 1)
            tracking.append(f"{event_time:%Y-%m-%d %H:%M:%S} {event}")
        return Logistics(logistics_id=logistics_id, create_time=start,
                         delivered_time=end if delivered else None,
                         logistics_tracking="\n".join(tracking), logistics_category=category)

    def postsale(self, order: OrderInfo, user_index: int, index: int, closed: bool,
                 rng: random.Random) -> Postsale:
        kind = KINDS[(user_index + (1 if index % 10 == 8 else 2 if closed else 0)) % 3]
        flag = {"退款": "is_refund", "退货": "is_return", "换货": "is_exchange"}[kind]
        statuses = [status for status in self.catalog.postsale_statuses
                    if getattr(status, flag) and ((status.status_code >= 900) == closed)]
        if not statuses:
            raise ValueError(f"缺少{'已完成' if closed else '处理中'}的{kind}状态")
        status = statuses[(user_index // 3 + (1 if index % 10 == 8 else 0)) % len(statuses)]
        detail = rng.choice(order.order_detail)
        reasons = [reason.postsale_reason for reason in self.catalog.reasons
                   if reason.product_category in (None, detail.sku.sku_category)]
        created = order.delivered_time + timedelta(hours=rng.randint(6, 18))
        rejected = "未通过" in status.postsale_status or "拒绝" in status.postsale_status
        case = Postsale(
            postsale_id=f"pts_demo_{self.token(order.user_id)}_{index + 1:02}",
            create_time=created, order_detail_id=detail.order_detail_id,
            postsale_reason=rng.choice(reasons), postsale_status=status.postsale_status,
            receive_id=order.receive_id, postsale_type=kind,
            refund_amount=None if kind == "换货" else Decimal("0.00") if rejected else detail.final_amount,
            postsale_status_=status,
        )
        detail.postsale.append(case)
        if rejected or kind == "退款":
            case.complete_time = created + timedelta(hours=18) if closed else None
            return case
        # 审核阶段尚未寄回；处理中退款也没有退货物流。
        if not closed and status.status_code <= 420:
            return case
        returned = closed or (kind == "换货" and status.postsale_status == "换发货")
        return_start = created + timedelta(hours=8)
        returned_at = return_start + timedelta(hours=36)
        return_logistics = self.logistics(
            f"lgt_{case.postsale_id}_return", return_start, order.receive,
            returned, "退货" if kind == "退货" else "换货退货", rng,
            returned_at if returned else None,
        )
        case.logistics.append(return_logistics)
        if kind == "换货" and returned:
            exchange_start = returned_at + timedelta(hours=8)
            exchange = self.logistics(
                f"lgt_{case.postsale_id}_exchange", exchange_start, order.receive,
                closed, "换货发货", rng,
                exchange_start + timedelta(hours=36) if closed else None,
            )
            case.logistics.append(exchange)
            case.complete_time = exchange.delivered_time + timedelta(hours=6) if closed else None
        elif closed:
            case.complete_time = returned_at + timedelta(hours=6)
        return case

    def order(self, user: UserInfo, addresses: list[ReceiveInfo], index: int,
              orders_per_user: int = 10) -> OrderInfo:
        rng = self.rng(f"order:{user.user_id}:{index}")
        scenario = SCENARIOS[index % len(SCENARIOS)]
        age = {
            "待支付": timedelta(minutes=rng.randint(5, 25)),
            "待发货": timedelta(hours=rng.randint(2, 36)),
            "已发货": timedelta(hours=rng.randint(48, 96)),
            "已签收": timedelta(days=rng.randint(4, 8)),
            "售后中": timedelta(days=rng.randint(8, 16)),
            "近期完成": timedelta(days=rng.randint(6, 9)),
            "已取消": timedelta(hours=rng.randint(3, 120)),
            "历史完成": timedelta(days=rng.randint(30, 90)),
            "售后完成": timedelta(days=rng.randint(18, 28)),
        }[scenario]
        created = self.now - age
        address = rng.choice(addresses)
        status = "已完成" if scenario in ("近期完成", "历史完成", "售后完成") else scenario
        order = OrderInfo(
            order_id=f"ord_demo_{self.token(user.user_id)}_{index + 1:02}",
            user_id=user.user_id, receive_id=address.receive_id, receive=address,
            create_time=created, order_status=status,
        )
        count = rng.choices([1, 2, 3], [60, 30, 10])[0]
        anchor = (self.user_number(user.user_id) * orders_per_user + index) % len(self.catalog.skus)
        skus = [self.catalog.skus[anchor]]
        skus.extend(rng.sample([sku for sku in self.catalog.skus if sku not in skus], min(count - 1, len(self.catalog.skus) - 1)))
        for line, sku in enumerate(skus, 1):
            quantity = rng.choices([1, 2, 3], [80, 17, 3])[0]
            total = (sku.sku_price * quantity).quantize(CENT)
            discount = (total * Decimal(rng.choice([0, 0, 5, 10, 15])) / 100).quantize(CENT)
            order.order_detail.append(OrderDetail(
                order_detail_id=f"ordd_demo_{self.token(user.user_id)}_{index + 1:02}_{line}",
                order_id=order.order_id, sku_id=sku.sku_id, sku=sku,
                sku_name=sku.sku_name, sku_count=quantity,
                total_amount=total, discount_amount=discount, final_amount=total - discount,
            ))
        if status == "待支付":
            return order
        order.payment_time = created + timedelta(minutes=rng.randint(1, 20))
        if status == "已取消":
            order.complete_time = created + timedelta(minutes=30)
            if rng.choice([True, False]):
                order.payment_time = None
            return order
        if status == "待发货":
            return order
        start = order.payment_time + timedelta(hours=rng.randint(1, 12))
        delivered = status != "已发货"
        forward = self.logistics(
            f"lgt_{order.order_id}_forward", start, address, delivered, None, rng,
            start + timedelta(hours=rng.randint(24, 60)) if delivered else None)
        order.logistics.append(forward)
        order.delivered_time = forward.delivered_time
        if scenario == "近期完成":
            order.complete_time = self.now - timedelta(hours=rng.randint(6, 48))
        elif scenario == "历史完成":
            order.complete_time = order.delivered_time + timedelta(days=7)
        elif status == "售后中" or scenario == "售后完成":
            case = self.postsale(order, self.user_number(user.user_id) - 1001,
                                 index, scenario == "售后完成", rng)
            if scenario == "售后完成":
                order.complete_time = case.complete_time + timedelta(hours=6)
        return order

    def complaint(self, order: OrderInfo, index: int, record_id: int) -> LogisticsComplaintsRecord | None:
        if not order.logistics or (self.user_number(order.user_id) + index) % 6:
            return None
        logistics = order.logistics[0]
        last_line = logistics.logistics_tracking.splitlines()[-1]
        phase = "已签收" if logistics.delivered_time else "派送中" if "派送中" in last_line else "运输中"
        choices = [item.logistics_complaint for item in self.catalog.complaints if item.logistics_status == phase]
        if not choices:
            choices = [item.logistics_complaint for item in self.catalog.complaints]
        last_time = datetime.strptime(last_line[:19], "%Y-%m-%d %H:%M:%S")
        return LogisticsComplaintsRecord(
            record_id=record_id, logistics_id=logistics.logistics_id,
            user_id=order.user_id, complaint_time=min(last_time + timedelta(hours=1), self.now),
            logistics_complaint=self.rng(f"complaint:{order.order_id}").choice(choices),
        )


def order_errors(order: OrderInfo, now: datetime) -> list[str]:
    """校验业务含义，除了外键还检查金额、状态、收货人归属和完整时间线。"""
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(f"{order.order_id}: {message}")

    check(order.receive.user_id == order.user_id, "订单地址属于其他用户")
    times = [value for value in (order.create_time, order.payment_time, order.delivered_time, order.complete_time) if value is not None]
    check(times == sorted(times) and all(value <= now for value in times), "订单时间倒序或位于未来")
    check(bool(order.order_detail), "缺少订单明细")
    for detail in order.order_detail:
        check(detail.sku_count > 0 and detail.final_amount > 0, "商品数量或实付金额异常")
        check(detail.total_amount == detail.final_amount + detail.discount_amount, "金额无法对账")
        check(detail.discount_amount >= 0, "优惠金额为负数")
        for case in detail.postsale:
            check(case.receive_id == order.receive_id, "售后地址与订单不符")
            check(case.create_time >= order.delivered_time and case.create_time <= now, "售后申请时间异常")
            closed = case.postsale_status_.status_code >= 900
            check((case.complete_time is not None) == closed, "售后完成时间与状态不符")
            if case.complete_time:
                check(case.create_time <= case.complete_time <= now, "售后完成时间异常")
                if order.complete_time:
                    check(order.complete_time >= case.complete_time, "订单在售后处理完成前结束")
            check(case.refund_amount is None if case.postsale_type == "换货" else case.refund_amount is not None and 0 <= case.refund_amount <= detail.final_amount, "退款金额不合理")
            for logistics in case.logistics:
                check(logistics.create_time >= case.create_time, "退换物流早于售后申请")
            if case.postsale_type == "换货":
                returned = next((item for item in case.logistics if item.logistics_category == "换货退货"), None)
                exchange = next((item for item in case.logistics if item.logistics_category == "换货发货"), None)
                if exchange:
                    check(returned is not None and returned.delivered_time is not None and returned.delivered_time <= exchange.create_time, "换货发货早于退件签收")

    if order.order_status == "待支付":
        check(order.payment_time is None and order.complete_time is None and not order.logistics, "未付款订单含支付/完成/物流信息")
    elif order.order_status == "待发货":
        check(order.payment_time is not None and order.complete_time is None and not order.logistics, "待发货订单状态异常")
    elif order.order_status == "已取消":
        check(order.complete_time is not None and not order.logistics, "取消订单缺少关闭时间或仍有物流")
    else:
        check(order.payment_time is not None and bool(order.logistics), "发货订单缺少付款或物流")
        check(all(item.create_time >= order.payment_time for item in order.logistics), "物流早于支付")
        check(order.delivered_time == order.logistics[0].delivered_time, "订单签收时间与物流不一致")
        if order.order_status == "已发货":
            check(order.delivered_time is None and order.complete_time is None, "在途订单已被签收或完成")
        else:
            check(order.delivered_time is not None, "已收货订单缺少签收时间")
    cases = [case for detail in order.order_detail for case in detail.postsale]
    if order.order_status == "售后中":
        check(order.complete_time is None and any(case.complete_time is None for case in cases), "售后中订单没有进行中的售后")
    if order.order_status == "已完成":
        check(order.complete_time is not None and all(case.complete_time is not None for case in cases), "已完成订单仍有未完成售后")
    if order.order_status == "已签收":
        check(order.complete_time is None, "已签收订单已被提前完成")
    for logistics in list(order.logistics) + [item for case in cases for item in case.logistics]:
        check(len(logistics.logistics_tracking) <= 500, "物流轨迹超过字段长度")
        track_times = [datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S") for line in logistics.logistics_tracking.splitlines()[1:]]
        check(track_times == sorted(track_times) and track_times[0] == logistics.create_time and track_times[-1] <= now, "物流轨迹时间异常")
        if logistics.delivered_time is not None:
            check(track_times[-1] == logistics.delivered_time and logistics.logistics_tracking.endswith("已签收"), "物流签收状态与轨迹不一致")
    return errors


def validate_database(session: Session, user_ids: list[str] | None = None,
                      orders_per_user: int = 10, now: datetime | None = None) -> dict:
    session.flush()
    now = now or datetime.now()
    counts = table_counts(session)
    errors = [f"空表：{name}" for name, count in counts.items() if not count]
    for table in Base.metadata.sorted_tables:
        for constraint in table.foreign_key_constraints:
            target = next(iter(constraint.elements)).column.table
            condition = and_(*(item.parent == item.column for item in constraint.elements))
            populated = and_(*(item.parent.is_not(None) for item in constraint.elements))
            missing = session.scalar(select(func.count()).select_from(table.outerjoin(target, condition)).where(populated, next(iter(target.primary_key.columns)).is_(None)))
            if missing:
                errors.append(f"外键孤儿：{table.name} -> {target.name} ({missing})")
    orders = list(session.scalars(select(OrderInfo).where(OrderInfo.order_id.startswith("ord_demo_", autoescape=True)).options(
        selectinload(OrderInfo.receive), selectinload(OrderInfo.logistics),
        selectinload(OrderInfo.order_detail).selectinload(OrderDetail.postsale).selectinload(Postsale.postsale_status_),
        selectinload(OrderInfo.order_detail).selectinload(OrderDetail.postsale).selectinload(Postsale.logistics),
    )))
    per_user = {}
    for order in orders:
        errors.extend(order_errors(order, now))
        per_user[order.user_id] = per_user.get(order.user_id, 0) + 1
    for user_id in user_ids or per_user:
        user = session.get(UserInfo, user_id)
        if not user or not all([user.user_name, user.phone, user.email, user.register_time, user.last_login_time, user.member_level, user.user_status]):
            errors.append(f"用户资料不完整：{user_id}")
        if per_user.get(user_id, 0) < orders_per_user:
            errors.append(f"用户模拟订单不足：{user_id}")
        if user and not (user.register_time <= user.last_login_time <= now):
            errors.append(f"用户注册/登录时间异常：{user_id}")
        if user and any(order.create_time < user.register_time for order in orders if order.user_id == user_id):
            errors.append(f"用户注册前已有订单：{user_id}")
    generated_logistics = {item.logistics_id: order for order in orders for item in order.logistics}
    for complaint in session.scalars(select(LogisticsComplaintsRecord)):
        owner = generated_logistics.get(complaint.logistics_id)
        if owner:
            logistics = owner.logistics[0]
            last_time = datetime.strptime(logistics.logistics_tracking.splitlines()[-1][:19], "%Y-%m-%d %H:%M:%S")
            if complaint.user_id != owner.user_id or not (last_time <= complaint.complaint_time <= now):
                errors.append(f"投诉归属或时间异常：{complaint.record_id}")
    if errors:
        raise ValueError("数据校验失败：\n" + "\n".join(errors[:30]))
    return {"passed": True, "foreign_keys": "无孤儿记录", "validated_orders": len(orders), "table_counts": counts}


def generate_data(session: Session, start_user_id: int, users: int,
                  include_existing_users: bool = False, orders_per_user: int = 10,
                  seed: int = 42, now: datetime | None = None) -> dict:
    if users < 1 or start_user_id < 1 or orders_per_user < 10:
        raise ValueError("用户数量和起始 ID 必须为正数，每用户订单数至少为 10")
    before = table_counts(session)
    ensure_reference_data(session)
    generator = DemoGenerator(Catalog.load(session), seed=seed, now=now)
    users_by_id = {user.user_id: user for user in session.scalars(select(UserInfo))}
    target_ids = [str(number) for number in range(start_user_id, start_user_id + users)]
    for user_id in target_ids:
        if user_id not in users_by_id:
            user = UserInfo(user_id=user_id)
            session.add(user)
            users_by_id[user_id] = user
    if include_existing_users:
        target_ids = sorted(users_by_id, key=lambda value: (generator.user_number(value), value))
    existing_orders = set(session.scalars(select(OrderInfo.order_id)))
    next_complaint_id = (session.scalar(select(func.max(LogisticsComplaintsRecord.record_id))) or 0) + 1
    for user_id in target_ids:
        user = users_by_id[user_id]
        generator.fill_profile(user)
        addresses = []
        for candidate in generator.addresses(user):
            address = session.get(ReceiveInfo, candidate.receive_id)
            if address is None:
                # 收货信息还有复合唯一键；复用具有相同联系人、地址的现有记录。
                columns = ("user_id", "receiver_name", "receiver_phone", "receive_province", "receive_city", "receive_district", "receive_street_address")
                address = session.scalar(select(ReceiveInfo).filter_by(**{key: getattr(candidate, key) for key in columns}))
                if address is None:
                    session.add(candidate)
                    address = candidate
            addresses.append(address)
        for index in range(orders_per_user):
            order_id = f"ord_demo_{generator.token(user_id)}_{index + 1:02}"
            if order_id in existing_orders:
                continue
            order = generator.order(user, addresses, index, orders_per_user)
            errors = order_errors(order, generator.now)
            if errors:
                raise ValueError("\n".join(errors))
            session.add(order)
            complaint = generator.complaint(order, index, next_complaint_id)
            if complaint:
                session.add(complaint)
                next_complaint_id += 1
    validation = validate_database(session, target_ids, orders_per_user, generator.now)
    after = validation["table_counts"]
    samples = []
    for user_id in target_ids[:5]:
        user = users_by_id[user_id]
        orders = list(session.scalars(select(OrderInfo).where(OrderInfo.user_id == user_id).order_by(OrderInfo.order_id)))
        samples.append({"user_id": user_id, "user_name": user.user_name, "member_level": user.member_level,
                        "orders": [{"order_id": order.order_id, "status": order.order_status} for order in orders]})
    return {
        "generated_at": generator.now.isoformat(), "seed": seed,
        "requested_user_ids": [str(start_user_id), str(start_user_id + users - 1)],
        "covered_users": len(target_ids), "before": before, "after": after,
        "added": {name: after[name] - count for name, count in before.items()},
        "validation": validation, "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=100, help="目标用户 ID 区间的数量，默认 100")
    parser.add_argument("--start-user-id", type=int, default=1001, help="固定用户 ID 区间起点，已存在的用户会复用")
    parser.add_argument("--orders-per-user", type=int, default=10)
    parser.add_argument("--include-existing-users", action="store_true", help="同时补齐区间之外的已有用户资料和模拟交易")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-only", action="store_true", help="只校验，不备份或写入")
    args = parser.parse_args()
    if not args.validate_only and (args.users < 1 or args.start_user_id < 1 or args.orders_per_user < 10):
        parser.error("用户数量和起始 ID 必须为正数，每用户订单数至少为 10")
    engine = database_engine()
    try:
        if args.validate_only:
            with Session(engine) as session:
                print(json.dumps(validate_database(session), ensure_ascii=False, indent=2))
            return
        backup = backup_database(engine)
        print(f"原始数据库已备份：{backup}", flush=True)
        create_tables(engine)
        with Session(engine) as session, session.begin():
            report = generate_data(session, args.start_user_id, args.users,
                                   args.include_existing_users, args.orders_per_user, args.seed)
        from wj_ai.api.auth import AuthService
        from sqlalchemy.orm import sessionmaker
        AuthService(sessionmaker(bind=engine)).initialize()
        report["backup"] = str(backup)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        report_path = OUTPUT_DIR / "latest-report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"完成：新增 {report['added']['user_info']} 个用户，覆盖 {report['covered_users']} 个用户")
        for name, count in report["after"].items():
            print(f"  {name}: {count}（新增 {report['added'][name]}）")
        print(f"全部关联、金额、时间和状态校验通过。报告：{report_path}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
