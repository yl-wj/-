# -*- coding: utf-8 -*-
"""
检验脚本：给 build_graph.py 建出来的图数据库做一轮「体检」——只读，不写任何数据。

为什么可信：脚本里的「预期值」不是抄死的数字，而是直接复用 build_graph.py 的
read_form() + split_nodes_rels()，把同一份表单重新拆一遍算出来的；
再拿这份预期去和数据库里的实际数据逐项对账。

检查清单：
  [1] 连接       能否连上、Neo4j 版本
  [2] 唯一约束    8 个主键约束是否齐全（先有约束、后有数据）
  [3] 节点对账    每个标签的节点数 vs 表单拆分结果
  [4] 关系对账    每种关系的条数 + 方向/端点是否落在预期标签上
  [5] 数据卫生    孤立节点 / 示例标签之外的杂数据 / created_at 类型 / 多值列抽查
  [6] 业务抽查    12 条真实查询：排行 / 分布 / 交叉 / 时间线 / 多跳

用法（默认直接对准教程练习库，参数含义与 build_graph.py 一致）：
  python check_graph.py
  python check_graph.py --uri bolt://127.0.0.1:7687 --password Atguigu.123   # 换库时显式传参

退出码：全部通过 = 0，有未通过项 = 1（方便重跑时脚本化判断）。
"""
from __future__ import annotations

import argparse
import contextlib
import io

from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from neo4j.time import DateTime

from build_graph import FORM_CSV, NODE_KEYS, REL_SPECS, read_form, split_nodes_rels

DEMO_LABELS = list(NODE_KEYS)


class Checker:
    """累计检查结果的小账本。"""

    def __init__(self) -> None:
        self.total = 0
        self.failed = 0

    def check(self, ok: bool, title: str, detail: str = "") -> None:
        self.total += 1
        if not ok:
            self.failed += 1
        tag = "OK  " if ok else "FAIL"
        suffix = f"  {detail}" if detail else ""
        print(f"  [{tag}] {title}{suffix}")


def load_baseline() -> tuple[dict[str, int], dict[str, int], dict[str, list[str]]]:
    """复用 build_graph 的清洗+拆分逻辑，算出表单「应该拆出」什么。"""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):  # 屏蔽 read_form/split_nodes_rels 的日志
        rows = read_form()
        split = split_nodes_rels(rows)
    expected_nodes = {label: len(items) for label, items in split["nodes"].items()}
    expected_rels = {rel: len(items) for rel, items in split["rels"].items()}
    tag_expect: dict[str, list[str]] = {}
    for row in split["rels"]["HAS_TAG"]:
        tag_expect.setdefault(row["from"], []).append(row["to"])
    return expected_nodes, expected_rels, tag_expect


def check_connection(driver, database: str, checker: Checker) -> None:
    driver.verify_connectivity()
    record = driver.execute_query(
        "CALL dbms.components() YIELD name, versions, edition "
        "RETURN name, versions[0] AS version, edition",
        database_=database,
    ).records[0]
    checker.check(True, "连接可用", f"{record['name']} {record['version']}（{record['edition']}）")


def check_constraints(driver, database: str, checker: Checker) -> None:
    names = {
        record["name"]
        for record in driver.execute_query("SHOW CONSTRAINTS", database_=database).records
    }
    wanted = [f"{label.lower()}_{prop}_unique" for label, prop in NODE_KEYS.items()]
    missing = [name for name in wanted if name not in names]
    checker.check(
        not missing,
        f"唯一约束 {len(wanted) - len(missing)}/{len(wanted)} 个就绪",
        "缺失: " + ", ".join(missing) if missing else "",
    )


def check_node_counts(driver, database: str, expected: dict[str, int], checker: Checker) -> int:
    actual_total = 0
    for label, expected_count in expected.items():
        actual = driver.execute_query(
            f"MATCH (n:{label}) RETURN count(n) AS c", database_=database
        ).records[0]["c"]
        actual_total += actual
        checker.check(
            actual == expected_count,
            f"{label:<10}",
            f"预期 {expected_count:>3} / 实际 {actual:>3}",
        )
    return actual_total


def check_rel_counts(driver, database: str, expected: dict[str, int], checker: Checker) -> None:
    for rel, expected_count in expected.items():
        start_label, _, end_label, _ = REL_SPECS[rel]
        actual = driver.execute_query(
            f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c", database_=database
        ).records[0]["c"]
        forward = driver.execute_query(
            f"MATCH (:{start_label})-[r:{rel}]->(:{end_label}) RETURN count(r) AS c",
            database_=database,
        ).records[0]["c"]
        ok = actual == expected_count and forward == actual
        detail = f"预期 {expected_count:>3} / 实际 {actual:>3}"
        if forward != actual:
            detail += f"（方向或端点异常：只有 {forward} 条从 {start_label} 指向 {end_label}）"
        checker.check(ok, f"{rel:<11}", detail)


def check_hygiene(driver, database: str, tag_expect: dict[str, list[str]], checker: Checker) -> None:
    isolated = driver.execute_query(
        "MATCH (n) WHERE NOT (n)--() AND any(lb IN labels(n) WHERE lb IN $labels) "
        "RETURN count(n) AS c",
        labels=DEMO_LABELS,
        database_=database,
    ).records[0]["c"]
    checker.check(isolated == 0, "没有孤立节点", f"{isolated} 个" if isolated else "0 个")

    outside = driver.execute_query(
        "MATCH (n) WHERE NOT any(lb IN labels(n) WHERE lb IN $labels) RETURN count(n) AS c",
        labels=DEMO_LABELS,
        database_=database,
    ).records[0]["c"]
    checker.check(
        outside == 0,
        "没有示例标签之外的杂数据",
        f"发现 {outside} 个（这部分不是本示例导入的）" if outside else "0 个",
    )

    created = driver.execute_query(
        "MATCH (t:Ticket) RETURN t.created_at AS value", database_=database
    ).records
    bad = sum(1 for record in created if not isinstance(record["value"], DateTime))
    checker.check(
        bad == 0,
        "created_at 是图数据库时间类型",
        f"{bad} 个不是（用字符串存时间会破坏时间比较/排序）"
        if bad
        else f"{len(created)} 个全部为 datetime",
    )

    spot_ticket, spot_tags = max(tag_expect.items(), key=lambda item: len(item[1]))
    got = driver.execute_query(
        "MATCH (:Ticket {ticket_no: $ticket_no})-[:HAS_TAG]->(tag:Tag) "
        "RETURN collect(tag.tag_name) AS tags",
        ticket_no=spot_ticket,
        database_=database,
    ).records[0]["tags"]
    ok = set(got) == set(spot_tags)
    detail = f"{spot_ticket} 预期 {len(spot_tags)} 个 / 实际 {len(got)} 个"
    if not ok:
        detail += f"（实际为 {sorted(got)}）"
    checker.check(ok, "多值列拆分抽查（标签最多的工单）", detail)


SHOWCASE_QUERIES = [
    (
        "问题类型排行",
        "MATCH (:Ticket)-[:OF_TYPE]->(it:IssueType) "
        "RETURN it.issue_type AS 问题类型, count(*) AS 工单数 ORDER BY 工单数 DESC LIMIT 5",
    ),
    (
        "品牌被投诉排行",
        "MATCH (:Ticket)-[:ABOUT]->(:Product)-[:BELONGS_TO]->(b:Brand) "
        "RETURN b.brand_name AS 品牌, count(*) AS 工单数 ORDER BY 工单数 DESC LIMIT 5",
    ),
    (
        "处理状态分布",
        "MATCH (t:Ticket) RETURN t.status AS 状态, count(*) AS 工单数 ORDER BY 工单数 DESC",
    ),
    (
        "客服处理量排行",
        "MATCH (:Ticket)-[:HANDLED_BY]->(a:Agent) "
        "RETURN a.agent_name AS 客服, count(*) AS 工单数 ORDER BY 工单数 DESC LIMIT 5",
    ),
    (
        "标签热度",
        "MATCH (:Ticket)-[:HAS_TAG]->(tag:Tag) "
        "RETURN tag.tag_name AS 标签, count(*) AS 次数 ORDER BY 次数 DESC LIMIT 5",
    ),
    (
        "被多个客户投诉的商品",
        "MATCH (c:Customer)-[:SUBMITTED]->(:Ticket)-[:ABOUT]->(p:Product) "
        "RETURN p.product_name AS 商品, count(DISTINCT c) AS 客户数, count(*) AS 工单数 "
        "ORDER BY 客户数 DESC, 工单数 DESC LIMIT 5",
    ),
    (
        "客户 C001 的工单时间线",
        "MATCH (c:Customer {customer_id: 'C001'})-[:SUBMITTED]->(t:Ticket)-[:ABOUT]->(p:Product) "
        "RETURN t.ticket_no AS 工单, t.created_at AS 时间, p.product_name AS 商品, t.status AS 状态 "
        "ORDER BY t.created_at",
    ),
    # ---- 补充的 5 条一线业务问题 ----
    (
        "品牌-问题类型交叉分析",
        "MATCH (t:Ticket)-[:ABOUT]->(:Product)-[:BELONGS_TO]->(b:Brand), "
        "(t)-[:OF_TYPE]->(it:IssueType) "
        "RETURN b.brand_name AS 品牌, it.issue_type AS 问题类型, count(*) AS 工单数 "
        "ORDER BY 工单数 DESC LIMIT 10",
    ),
    (
        "重点客户（黄金/白银）的未结工单",
        "MATCH (c:Customer)-[:SUBMITTED]->(t:Ticket) "
        "WHERE c.level IN ['黄金', '白银'] AND t.status IN ['处理中', '已升级'] "
        "RETURN c.customer_id AS 客户ID, c.name AS 客户, c.level AS 等级, "
        "t.ticket_no AS 工单, t.status AS 状态, t.created_at AS 创建时间 "
        "ORDER BY t.created_at",
    ),
    (
        "未结工单积压榜（最久 Top5）",
        "MATCH (c:Customer)-[:SUBMITTED]->(t:Ticket)-[:OF_TYPE]->(it:IssueType) "
        "WHERE t.status IN ['处理中', '已升级'] "
        "RETURN t.ticket_no AS 工单, c.name AS 客户, it.issue_type AS 问题类型, "
        "t.status AS 状态, t.created_at AS 创建时间 "
        "ORDER BY t.created_at LIMIT 5",
    ),
    (
        "客服解决率对比",
        "MATCH (t:Ticket)-[:HANDLED_BY]->(a:Agent) "
        "WITH a.agent_name AS 客服, count(*) AS 工单数, "
        "sum(CASE WHEN t.status = '已解决' THEN 1 ELSE 0 END) AS 已解决 "
        "RETURN 客服, 工单数, 已解决, round(100.0 * 已解决 / 工单数, 1) AS 解决率 "
        "ORDER BY 解决率 DESC",
    ),
    (
        "重复投诉识别（同客户同商品）",
        "MATCH (c:Customer)-[:SUBMITTED]->(t:Ticket)-[:ABOUT]->(p:Product) "
        "WITH c, p, count(*) AS 投诉次数, collect(t.ticket_no) AS 工单列表 "
        "WHERE 投诉次数 > 1 "
        "RETURN c.name AS 客户, p.product_name AS 商品, 投诉次数, 工单列表 "
        "ORDER BY 投诉次数 DESC, 客户",
    ),
]


def showcase(driver, database: str) -> None:
    for title, query in SHOWCASE_QUERIES:
        print(f"    -- {title} --")
        try:
            records = driver.execute_query(query, database_=database).records
        except Exception as exc:  # 单条查询失败不中断整份报告
            print(f"      （查询失败：{type(exc).__name__}: {exc}）")
            continue
        if not records:
            print("      （无结果）")
        for record in records[:8]:
            print("      " + " | ".join(str(value) for value in record.values()))
        if len(records) > 8:
            print(f"      ...（共 {len(records)} 行）")


def main() -> None:
    parser = argparse.ArgumentParser(description="给 build_graph.py 建出的图数据库做体检（只读）")
    parser.add_argument("--uri", default="bolt://127.0.0.1:17690",
                        help="默认指向教程练习库（见 README 快速开始）")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default="tutorial123", help="教程练习库的默认密码")
    parser.add_argument("--database", default="neo4j")
    args = parser.parse_args()

    expected_nodes, expected_rels, tag_expect = load_baseline()
    print("=" * 60)
    print("图数据库体检：check_graph.py（只读，不写入任何数据）")
    print(f"目标    {args.uri}（database={args.database}）")
    print(
        f"基线    {FORM_CSV.name} 的拆分预期："
        f"{sum(expected_nodes.values())} 个节点 / {sum(expected_rels.values())} 条关系"
    )
    print("=" * 60)

    checker = Checker()
    driver = GraphDatabase.driver(
        args.uri,
        auth=(args.user, args.password),
        # 静音「label/关系类型不存在」这类服务器通知：连错库时它们会刷屏，
        # 判断交给下面的对账报告（FAIL 行）就好
        notifications_disabled_classifications=["UNRECOGNIZED"],
    )
    try:
        print("\n[1] 连接")
        try:
            check_connection(driver, args.database, checker)
        except AuthError:
            raise SystemExit(
                "连接失败：用户名或密码不对。\n"
                f"  当前参数: {args.uri} user={args.user}\n"
                "  教程练习库是 bolt://127.0.0.1:17690 + tutorial123；\n"
                "  本机课程图谱（7687）的密码在项目 .env 的 NEO4J_PASSWORD。"
            )
        except ServiceUnavailable as exc:
            raise SystemExit(
                f"连接失败：{args.uri} 上没有可用的 Neo4j。\n"
                "  练习库的启动命令见 graph_tutorial/README.md 的「快速开始」。"
            ) from exc

        print("\n[2] 唯一约束")
        check_constraints(driver, args.database, checker)

        print("\n[3] 节点数量对账")
        actual_total = check_node_counts(driver, args.database, expected_nodes, checker)
        if actual_total == 0:
            print(
                "  [提示] 库里还没有任何示例节点，先运行：\n"
                "         python build_graph.py --uri bolt://127.0.0.1:17690 --password tutorial123"
            )

        print("\n[4] 关系数量对账（含方向/端点）")
        check_rel_counts(driver, args.database, expected_rels, checker)

        print("\n[5] 数据卫生")
        check_hygiene(driver, args.database, tag_expect, checker)

        print("\n[6] 业务查询抽查")
        showcase(driver, args.database)
    finally:
        driver.close()

    print("\n" + "=" * 60)
    if checker.failed:
        print(f"结论：{checker.total - checker.failed}/{checker.total} 项通过，"
              f"有 {checker.failed} 项未通过，请看上面的 FAIL 行。")
        raise SystemExit(1)
    print(f"结论：{checker.total}/{checker.total} 项全部通过，数据库与表单完全一致。")


if __name__ == "__main__":
    main()
