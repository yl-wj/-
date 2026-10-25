# -*- coding: utf-8 -*-
r"""
初始化 ECS 电商客服 Demo 的业务数据库。

课程文档里"执行 ecs.sql 创建表"这一步，实际提供的 ecs.sql 只有
drop/create/use 三行，既没有 CREATE TABLE，也没有基础字典数据。
这里按 actions/db_table_class.py 的 ORM 定义补齐这两部分：

1. 建库（等价于 ecs.sql 的三行 SQL）
2. 建表（等价于原 ecs.sql 中的 CREATE TABLE 部分）
3. 写入基础/字典数据：region、product_category、sku_info、order_status、
   postsale_status、postsale_reason、logistics_company、logistics_complaint、user_info

交易数据（收货信息、订单、物流、售后）由 gen_data.py 生成。
脚本可重复执行，已有数据会跳过或更新，不会产生重复行。

用法：
    cd ecs_demo
    ..\.venv\Scripts\python.exe init_db.py            # 建库建表 + 初始化字典数据
    ..\.venv\Scripts\python.exe init_db.py --reset    # 先删库再重建
"""

from __future__ import annotations

import os
import sys
from decimal import Decimal
from pathlib import Path

import pymysql
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateColumn

from actions.db_table_class import (
    Base,
    LogisticsCompany,
    LogisticsComplaint,
    OrderStatus,
    PostsaleReason,
    PostsaleStatus,
    ProductCategory,
    Region,
    SkuInfo,
    UserInfo,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

db_host = os.getenv("MYSQL_HOST", "localhost")
db_port = int(os.getenv("MYSQL_PORT", "3306"))
db_name = os.getenv("MYSQL_DB", "ecs")
db_user_name = os.getenv("MYSQL_USER", "root")
db_password = os.getenv("MYSQL_PASSWORD", "")

url = (
    f"mysql+pymysql://{db_user_name}:{db_password}"
    f"@{db_host}:{db_port}/{db_name}?charset=utf8"
)

# 行政区划：生成收货信息时从这里随机挑选省市区
REGIONS = [
    ("北京市", "北京市", "朝阳区"),
    ("北京市", "北京市", "海淀区"),
    ("北京市", "北京市", "东城区"),
    ("上海市", "上海市", "浦东新区"),
    ("上海市", "上海市", "徐汇区"),
    ("上海市", "上海市", "静安区"),
    ("广东省", "广州市", "天河区"),
    ("广东省", "广州市", "越秀区"),
    ("广东省", "深圳市", "南山区"),
    ("广东省", "深圳市", "福田区"),
    ("广东省", "东莞市", "莞城街道"),
    ("浙江省", "杭州市", "西湖区"),
    ("浙江省", "杭州市", "余杭区"),
    ("浙江省", "宁波市", "鄞州区"),
    ("江苏省", "南京市", "鼓楼区"),
    ("江苏省", "南京市", "江宁区"),
    ("江苏省", "苏州市", "姑苏区"),
    ("四川省", "成都市", "武侯区"),
    ("四川省", "成都市", "锦江区"),
    ("湖北省", "武汉市", "洪山区"),
    ("湖北省", "武汉市", "武昌区"),
    ("陕西省", "西安市", "雁塔区"),
    ("陕西省", "西安市", "未央区"),
    ("山东省", "济南市", "历下区"),
    ("山东省", "青岛市", "市南区"),
    ("河南省", "郑州市", "金水区"),
    ("福建省", "厦门市", "思明区"),
    ("湖南省", "长沙市", "岳麓区"),
    ("天津市", "天津市", "和平区"),
    ("天津市", "天津市", "南开区"),
    ("重庆市", "重庆市", "渝北区"),
    ("重庆市", "重庆市", "渝中区"),
]

PRODUCT_CATEGORIES = [
    "手机数码",
    "家用电器",
    "服饰鞋包",
    "美妆护肤",
    "食品生鲜",
    "母婴玩具",
]

# (sku_id, sku_name, sku_price, sku_category, sku_count)
SKUS = [
    ("sku1001", "智能手机 Pro 12+256GB", Decimal("3999.00"), "手机数码", 500),
    ("sku1002", "真无线蓝牙耳机", Decimal("499.00"), "手机数码", 1200),
    ("sku1003", "智能运动手表", Decimal("1299.00"), "手机数码", 300),
    ("sku2001", "变频空调 1.5匹", Decimal("2799.00"), "家用电器", 200),
    ("sku2002", "滚筒洗衣机 10kg", Decimal("3299.00"), "家用电器", 150),
    ("sku2003", "扫地机器人", Decimal("1899.00"), "家用电器", 260),
    ("sku3001", "男士休闲夹克", Decimal("399.00"), "服饰鞋包", 800),
    ("sku3002", "女士碎花连衣裙", Decimal("299.00"), "服饰鞋包", 950),
    ("sku3003", "轻量运动跑鞋", Decimal("459.00"), "服饰鞋包", 700),
    ("sku4001", "保湿修护精华水 150ml", Decimal("329.00"), "美妆护肤", 600),
    ("sku4002", "清爽美白防晒霜 SPF50", Decimal("199.00"), "美妆护肤", 1000),
    ("sku4003", "氨基酸温和洁面乳", Decimal("89.00"), "美妆护肤", 1500),
    ("sku5001", "新疆冰糖心苹果 5斤", Decimal("49.90"), "食品生鲜", 2000),
    ("sku5002", "五常稻花香大米 10斤", Decimal("79.90"), "食品生鲜", 1800),
    ("sku5003", "原切冷鲜牛排套餐", Decimal("129.00"), "食品生鲜", 400),
    ("sku6001", "婴儿超薄纸尿裤 L码", Decimal("139.00"), "母婴玩具", 900),
    ("sku6002", "儿童益智积木套装", Decimal("199.00"), "母婴玩具", 500),
    ("sku6003", "轻便可折叠婴儿推车", Decimal("899.00"), "母婴玩具", 120),
]

# 状态码决定订单能走哪些流程（action_order.py / action_postsale.py 里的判断）：
#   <=310 待发货之前（可取消）
#   <=320 已签收之前（可修改收货信息）
#   >=330 已签收及之后（可查物流、可申请售后）
#   >=400 存在售后信息
ORDER_STATUSES = [
    ("待支付", 300),
    ("待发货", 310),
    ("已发货", 320),
    ("已签收", 330),
    ("售后中", 400),
    ("已完成", 500),
    ("已取消", 600),
]

# (postsale_status, is_refund, is_return, is_exchange, status_code)
# 100~499 为处理中，900~920 为已完成（gen_data.py 按这两个区间取数）。
# 其中 421~499 这一段会被 gen_data.py 用来生成退货/换货的物流轨迹，
# 所以"退货中/换退货/换发货"必须落在这个区间，不能设在 420 以下。
POSTSALE_STATUSES = [
    ("退款待审核", 1, 0, 0, 100),
    ("退款处理中", 1, 0, 0, 200),
    ("退款成功", 1, 0, 0, 900),
    ("退货待审核", 0, 1, 0, 410),
    ("退货中", 0, 1, 0, 430),
    ("退货成功", 0, 1, 0, 910),
    ("换货待审核", 0, 0, 1, 420),
    ("换退货", 0, 0, 1, 440),
    ("换发货", 0, 0, 1, 450),
    ("换货成功", 0, 0, 1, 920),
]

# (售后原因, 适用商品类别)，适用类别为 None 表示通用原因
POSTSALE_REASONS = [
    ("手机屏幕有划痕", "手机数码"),
    ("手机电池耗电异常", "手机数码"),
    ("手机无法正常开机", "手机数码"),
    ("与商品描述不符", "手机数码"),
    ("电器噪音过大", "家用电器"),
    ("电器无法正常启动", "家用电器"),
    ("电器外观有磕碰", "家用电器"),
    ("安装服务不满意", "家用电器"),
    ("尺码不合适", "服饰鞋包"),
    ("面料与描述不符", "服饰鞋包"),
    ("收到商品有污渍", "服饰鞋包"),
    ("款式与图片有差异", "服饰鞋包"),
    ("使用后皮肤过敏", "美妆护肤"),
    ("外包装破损漏液", "美妆护肤"),
    ("商品临期或已过期", "美妆护肤"),
    ("气味不喜欢", "美妆护肤"),
    ("生鲜到货时已变质", "食品生鲜"),
    ("食品包装破损", "食品生鲜"),
    ("口感与描述不符", "食品生鲜"),
    ("分量不足", "食品生鲜"),
    ("宝宝使用后出现过敏", "母婴玩具"),
    ("玩具存在安全隐患", "母婴玩具"),
    ("商品有明显异味", "母婴玩具"),
    ("做工粗糙有毛刺", "母婴玩具"),
    ("拍错了不想要了", None),
    ("重复下单", None),
    ("七天无理由退货", None),
]

LOGISTICS_COMPANIES = [
    "顺丰速运",
    "京东物流",
    "中通快递",
    "圆通速递",
    "韵达快递",
    "申通快递",
    "邮政EMS",
]

# (物流状态, 物流投诉内容)
LOGISTICS_COMPLAINTS = [
    ("已揽收", "揽收后长时间没有物流更新"),
    ("运输中", "运输途中长时间停留不动"),
    ("派送中", "快递员未按约定时间派送"),
    ("派送中", "未经同意放入快递柜"),
    ("已签收", "未收到货物但显示已签收"),
    ("已签收", "包裹被他人代收未通知"),
]

# 默认测试用户，action_order.py 里 user_id 槽位的兜底值就是 1001
USERS = ["1001", "1002", "1003", "1004", "1005"]


def create_database(reset: bool = False) -> None:
    """创建 ecs 数据库，reset=True 时先删库"""
    conn = pymysql.connect(
        host=db_host,
        port=db_port,
        user=db_user_name,
        password=db_password,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cur:
            if reset:
                cur.execute(f"drop database if exists `{db_name}`")
                print(f"已删除数据库 {db_name}")
            cur.execute(
                f"create database if not exists `{db_name}` "
                f"default character set utf8mb4"
            )
        conn.commit()
        print(f"数据库 {db_name} 就绪")
    finally:
        conn.close()


def create_tables(engine) -> None:
    """依据 ORM 定义建表"""
    Base.metadata.create_all(engine)
    ensure_user_profile_columns(engine)
    print(f"建表完成，共 {len(Base.metadata.tables)} 张表：")
    for name in sorted(Base.metadata.tables):
        print(f"  - {name}")


def ensure_user_profile_columns(engine) -> list[str]:
    """为已有的 ID 用户表补充可空资料列，保留原有用户及关联记录。"""
    existing = {column["name"] for column in inspect(engine).get_columns("user_info")}
    added = []
    with engine.begin() as connection:
        for column in UserInfo.__table__.columns:
            if column.name in existing:
                continue
            definition = str(CreateColumn(column).compile(dialect=engine.dialect))
            connection.exec_driver_sql(f"ALTER TABLE user_info ADD COLUMN {definition}")
            added.append(column.name)
    if added:
        print(f"用户资料列已补齐：{', '.join(added)}")
    return added


def seed_data(engine) -> None:
    """写入基础/字典数据，可重复执行"""
    with Session(engine) as session:
        for province, city, district in REGIONS:
            session.merge(Region(province=province, city=city, district=district))

        for name in PRODUCT_CATEGORIES:
            session.merge(ProductCategory(product_category=name))

        for sku_id, sku_name, sku_price, sku_category, sku_count in SKUS:
            session.merge(
                SkuInfo(
                    sku_id=sku_id,
                    sku_name=sku_name,
                    sku_price=sku_price,
                    sku_category=sku_category,
                    sku_count=sku_count,
                )
            )

        for order_status, status_code in ORDER_STATUSES:
            session.merge(
                OrderStatus(order_status=order_status, status_code=status_code)
            )

        for (
            postsale_status,
            is_refund,
            is_return,
            is_exchange,
            status_code,
        ) in POSTSALE_STATUSES:
            session.merge(
                PostsaleStatus(
                    postsale_status=postsale_status,
                    is_refund=is_refund,
                    is_return=is_return,
                    is_exchange=is_exchange,
                    status_code=status_code,
                )
            )

        # postsale_reason 的售后原因是主键，去重后再写入
        seen_reasons = set()
        for reason, category in POSTSALE_REASONS:
            if reason in seen_reasons:
                raise ValueError(f"售后原因重复：{reason}")
            seen_reasons.add(reason)
            session.merge(
                PostsaleReason(postsale_reason=reason, product_category=category)
            )

        for company_name in LOGISTICS_COMPANIES:
            session.merge(LogisticsCompany(company_name=company_name))

        for logistics_status, logistics_complaint in LOGISTICS_COMPLAINTS:
            session.merge(
                LogisticsComplaint(
                    logistics_status=logistics_status,
                    logistics_complaint=logistics_complaint,
                )
            )

        for user_id in USERS:
            if session.get(UserInfo, user_id) is None:
                session.add(UserInfo(user_id=user_id))

        session.commit()

    with Session(engine) as session:
        print("基础数据写入完成：")
        print(f"  - region:              {session.query(Region).count()}")
        print(f"  - product_category:    {session.query(ProductCategory).count()}")
        print(f"  - sku_info:            {session.query(SkuInfo).count()}")
        print(f"  - order_status:        {session.query(OrderStatus).count()}")
        print(f"  - postsale_status:     {session.query(PostsaleStatus).count()}")
        print(f"  - postsale_reason:     {session.query(PostsaleReason).count()}")
        print(f"  - logistics_company:   {session.query(LogisticsCompany).count()}")
        print(f"  - logistics_complaint: {session.query(LogisticsComplaint).count()}")
        print(f"  - user_info:           {session.query(UserInfo).count()}")


def main() -> None:
    if not db_password:
        raise SystemExit("未读取到 MYSQL_PASSWORD，请检查 ecs_demo/.env")

    reset = "--reset" in sys.argv[1:]
    create_database(reset=reset)

    engine = create_engine(url)
    create_tables(engine)
    seed_data(engine)
    from wj_ai.api.auth import AuthService
    from sqlalchemy.orm import sessionmaker
    result = AuthService(sessionmaker(bind=engine)).initialize()
    print(f"登录账号初始化完成：新增 {result['created_accounts']} 个账号，管理员 root/root")
    engine.dispose()

    print("\n下一步：生成模拟交易数据")
    print("    ..\\.venv\\Scripts\\python.exe gen_data.py")


if __name__ == "__main__":
    main()
