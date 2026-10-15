# -*- coding: utf-8 -*-
"""
从一张「客服工单表单」构建 Neo4j 图数据库 —— 完整流程演示脚本。

流程（对应 README 教程的步骤编号）：
  [1] 读表        read_form()          读取 CSV 表单，校验表头
  [2] 清洗+拆分   split_nodes_rels()   去空白/全角空格、拆多值列、拆节点与关系
  [3] 建约束      create_constraints() 先给"主键"建唯一约束，再导入
  [4] 导入        import_nodes/rels()  MERGE + UNWIND 批量写入（幂等，可重复执行）
  [5] 验证        verify()             数量对账 + 业务查询抽查
  可选            --wipe 清空示例数据 / --export 导出拆分后的分表 CSV

用法示例：
  python build_graph.py --uri bolt://127.0.0.1:17690 --user neo4j --password tutorial123

注意：默认连接 bolt://127.0.0.1:7687。建议先用 README 里的 docker 命令
起一个单独的练习库，不要对着本机已有的课程知识图谱直接跑。
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FORM_CSV = BASE_DIR / "data" / "tickets.csv"
DERIVED_DIR = BASE_DIR / "data" / "derived"

EXPECTED_HEADERS = [
    "工单编号", "客户ID", "客户姓名", "客户等级",
    "商品编码", "商品名称", "品牌", "商品类别", "商品单价",
    "问题类型", "问题标签", "处理客服", "处理状态", "创建时间", "问题描述",
]

# 各节点标签的"主键"属性：建唯一约束 + 导入时用作 MERGE 条件
NODE_KEYS = {
    "Customer": "customer_id",
    "Ticket": "ticket_no",
    "Product": "product_code",
    "Brand": "brand_name",
    "Category": "category_name",
    "IssueType": "issue_type",
    "Tag": "tag_name",
    "Agent": "agent_name",
}

# --wipe 只清空本示例用到的 8 类标签，绝不动库里其他数据
DEMO_LABELS = ["Tag", "Agent", "IssueType", "Category", "Brand", "Product", "Ticket", "Customer"]

# 关系定义：关系类型 -> (起点标签, 起点键, 终点标签, 终点键)
REL_SPECS = {
    "SUBMITTED": ("Customer", "customer_id", "Ticket", "ticket_no"),
    "ABOUT": ("Ticket", "ticket_no", "Product", "product_code"),
    "OF_TYPE": ("Ticket", "ticket_no", "IssueType", "issue_type"),
    "HANDLED_BY": ("Ticket", "ticket_no", "Agent", "agent_name"),
    "HAS_TAG": ("Ticket", "ticket_no", "Tag", "tag_name"),
    "BELONGS_TO": ("Product", "product_code", "Brand", "brand_name"),
    "IN_CATEGORY": ("Product", "product_code", "Category", "category_name"),
}


def log(stage: str, message: str) -> None:
    print(f"{stage} {message}", flush=True)


# ---------------------------------------------------------------- [1] 读表
def read_form() -> list[dict]:
    if not FORM_CSV.exists():
        raise SystemExit(f"表单文件不存在: {FORM_CSV}")
    with FORM_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_HEADERS:
            raise SystemExit(
                "表头不符合预期！\n"
                f"  期望: {EXPECTED_HEADERS}\n"
                f"  实际: {reader.fieldnames}"
            )
        rows = [dict(row) for row in reader]
    log("[1]", f"读取表单 {FORM_CSV.name}：{len(rows)} 行 x {len(EXPECTED_HEADERS)} 列")
    return rows


# ------------------------------------------------------------ [2] 清洗 + 拆分
_MULTI_SEPARATORS = re.compile(r"[,，]")


def clean_text(value: str) -> str:
    """统一清洗：去首尾空白、全角空格转半角、合并连续空白。"""
    value = (value or "").replace("\u3000", " ").strip()
    return re.sub(r"\s+", " ", value)


def clean_tags(value: str) -> list[str]:
    """多值列拆分：兼容半角/全角逗号，拆完去空白并去重（保序）。"""
    tags = []
    for piece in _MULTI_SEPARATORS.split(clean_text(value)):
        piece = piece.strip()
        if piece and piece not in tags:
            tags.append(piece)
    return tags


def normalize_datetime(value: str) -> str:
    """统一时间格式为 ISO 8601（Neo4j 的 datetime() 可直接解析）。"""
    text = clean_text(value)
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            return datetime.strptime(text, fmt).isoformat()
        except ValueError:
            continue
    raise SystemExit(f"无法解析的时间格式: {value!r}")


def split_nodes_rels(rows: list[dict]) -> dict:
    """核心 ETL：把表单每一行拆成
    1 个中心事件节点（Ticket） + 若干共享实体节点（客户/商品/品牌...） + 它们之间的关系。"""
    cleaners: list[str] = []
    customers: "OrderedDict[str, dict]" = OrderedDict()
    products: "OrderedDict[str, dict]" = OrderedDict()
    product_refs: "OrderedDict[str, dict]" = OrderedDict()  # 商品 -> 品牌/类别（用于建关系）
    brands: "OrderedDict[str, dict]" = OrderedDict()
    categories: "OrderedDict[str, dict]" = OrderedDict()
    issue_types: "OrderedDict[str, dict]" = OrderedDict()
    tags: "OrderedDict[str, dict]" = OrderedDict()
    agents: "OrderedDict[str, dict]" = OrderedDict()
    tickets: list[dict] = []
    rels: dict[str, list[dict]] = {rel: [] for rel in REL_SPECS}
    seen_ticket_no: set[str] = set()

    for line_no, raw in enumerate(rows, start=2):  # 第 1 行是表头，数据从第 2 行开始
        row = {key: (value or "") for key, value in raw.items()}
        ticket_no = clean_text(row["工单编号"])
        customer_id = clean_text(row["客户ID"])
        customer_name = clean_text(row["客户姓名"])
        level = clean_text(row["客户等级"])
        product_code = clean_text(row["商品编码"])
        product_name = clean_text(row["商品名称"])
        brand = clean_text(row["品牌"])
        category = clean_text(row["商品类别"])
        issue_type = clean_text(row["问题类型"])
        agent = clean_text(row["处理客服"])
        status = clean_text(row["处理状态"])
        created_at = normalize_datetime(row["创建时间"])
        description = clean_text(row["问题描述"])
        price = int(float(clean_text(row["商品单价"])))
        tag_list = clean_tags(row["问题标签"])

        # --- 清洗痕迹记录（示例表单里故意埋了几处坑，方便观察）---
        for column, original, cleaned in [
            ("客户姓名", row["客户姓名"], customer_name),
            ("商品名称", row["商品名称"], product_name),
            ("品牌", row["品牌"], brand),
            ("问题标签", row["问题标签"], ",".join(tag_list)),
        ]:
            if original != cleaned:
                cleaners.append(f"第{line_no}行 {column}: {original!r} -> {cleaned!r}")

        # --- 唯一性检查：表单主键绝不能重复 ---
        if ticket_no in seen_ticket_no:
            raise SystemExit(f"工单编号重复: {ticket_no}（第{line_no}行）")
        seen_ticket_no.add(ticket_no)

        # --- 实体去重：同一个值在多行反复出现 -> 只保留一个节点 ---
        customer = customers.setdefault(
            customer_id, {"customer_id": customer_id, "name": customer_name, "level": level}
        )
        if customer["name"] != customer_name:
            cleaners.append(
                f"第{line_no}行 客户 {customer_id} 姓名不一致: {customer_name!r} != "
                f"{customer['name']!r}，以首次出现为准"
            )
        product = products.get(product_code)
        if product is None:
            products[product_code] = {
                "product_code": product_code, "product_name": product_name, "price": price,
            }
            product_refs[product_code] = {"brand": brand, "category": category}
        else:
            if product["product_name"] != product_name or product["price"] != price:
                cleaners.append(
                    f"第{line_no}行 商品 {product_code} 名称/价格不一致: "
                    f"{product_name!r}/{price} != {product['product_name']!r}/{product['price']}，以首次出现为准"
                )
            if product_refs[product_code]["brand"] != brand:
                cleaners.append(
                    f"第{line_no}行 商品 {product_code} 品牌不一致: {brand!r} != "
                    f"{product_refs[product_code]['brand']!r}，以首次出现为准"
                )
            if product_refs[product_code]["category"] != category:
                cleaners.append(
                    f"第{line_no}行 商品 {product_code} 类别不一致: {category!r} != "
                    f"{product_refs[product_code]['category']!r}，以首次出现为准"
                )
        brands.setdefault(brand, {"brand_name": brand})
        categories.setdefault(category, {"category_name": category})
        issue_types.setdefault(issue_type, {"issue_type": issue_type})
        agents.setdefault(agent, {"agent_name": agent})
        for tag in tag_list:
            tags.setdefault(tag, {"tag_name": tag})

        # --- 本行产生的节点与关系 ---
        tickets.append(
            {"ticket_no": ticket_no, "status": status, "created_at": created_at, "description": description}
        )
        rels["SUBMITTED"].append({"from": customer_id, "to": ticket_no})
        rels["ABOUT"].append({"from": ticket_no, "to": product_code})
        rels["OF_TYPE"].append({"from": ticket_no, "to": issue_type})
        rels["HANDLED_BY"].append({"from": ticket_no, "to": agent})
        for tag in tag_list:
            rels["HAS_TAG"].append({"from": ticket_no, "to": tag})

    # 商品的品牌/类别关系（从商品引用表里提取，每个商品各一条）
    for code, refs in product_refs.items():
        rels["BELONGS_TO"].append({"from": code, "to": refs["brand"]})
        rels["IN_CATEGORY"].append({"from": code, "to": refs["category"]})

    nodes = {
        "Customer": list(customers.values()),
        "Ticket": tickets,
        "Product": list(products.values()),
        "Brand": list(brands.values()),
        "Category": list(categories.values()),
        "IssueType": list(issue_types.values()),
        "Tag": list(tags.values()),
        "Agent": list(agents.values()),
    }
    log("[2]", f"清洗+拆分完成：节点 {sum(len(v) for v in nodes.values())} 个，"
               f"关系 {sum(len(v) for v in rels.values())} 条，"
               f"修正/冲突记录 {len(cleaners)} 处")
    for entry in cleaners:
        print(f"      清洗: {entry}")
    return {"nodes": nodes, "rels": rels, "cleaners": cleaners}


# ---------------------------------------------------- [2.5] 导出分表（可选）
def export_derived(split: dict) -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    for label, rows in split["nodes"].items():
        path = DERIVED_DIR / f"nodes_{label.lower()}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    for rel, rows in split["rels"].items():
        path = DERIVED_DIR / f"rels_{rel.lower()}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["from", "to"])
            writer.writeheader()
            writer.writerows(rows)
    log("[+]", f"已导出拆分后的分表 CSV 到 {DERIVED_DIR}")


# ------------------------------------------------------------ [3] 建约束/导入
def create_constraints(driver, database: str) -> None:
    for label, prop in NODE_KEYS.items():
        driver.execute_query(
            f"CREATE CONSTRAINT {label.lower()}_{prop}_unique IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE",
            database_=database,
        )
    log("[3]", f"唯一约束 {len(NODE_KEYS)} 个就绪")


def import_nodes(driver, database: str, label: str, rows: list[dict]) -> None:
    key_prop = NODE_KEYS[label]
    props = [prop for prop in rows[0].keys() if prop != key_prop]
    query = f"UNWIND $rows AS row MERGE (n:{label} {{{key_prop}: row.{key_prop}}})"
    if props:
        set_clause = ", ".join(f"n.{prop} = row.{prop}" for prop in props)
        query += f" SET {set_clause}"
    driver.execute_query(query, rows=rows, database_=database)
    log("    ", f"{label:<10} {len(rows):>3} 个")


def import_tickets(driver, database: str, rows: list[dict]) -> None:
    query = (
        "UNWIND $rows AS row "
        "MERGE (n:Ticket {ticket_no: row.ticket_no}) "
        "SET n.status = row.status, n.description = row.description, "
        "n.created_at = datetime(row.created_at)"
    )
    driver.execute_query(query, rows=rows, database_=database)
    log("    ", f"{'Ticket':<10} {len(rows):>3} 个（created_at 转成图数据库时间类型）")


def import_rels(driver, database: str, rel: str, rows: list[dict]) -> None:
    start_label, start_key, end_label, end_key = REL_SPECS[rel]
    query = (
        f"UNWIND $rows AS row "
        f"MATCH (a:{start_label} {{{start_key}: row.from}}) "
        f"MATCH (b:{end_label} {{{end_key}: row.to}}) "
        f"MERGE (a)-[:{rel}]->(b)"
    )
    driver.execute_query(query, rows=rows, database_=database)
    log("    ", f"{rel:<10} {len(rows):>3} 条")


# ------------------------------------------------------------------ [4] 验证
def verify(driver, database: str) -> None:
    log("[4]", "验证：数量对账")
    label_counts = {}
    for label in NODE_KEYS:
        record = driver.execute_query(
            f"MATCH (n:{label}) RETURN count(n) AS c", database_=database
        ).records[0]
        label_counts[label] = record["c"]
        print(f"    {label:<10} {record['c']:>4} 个节点")
    rel_counts = {}
    for rel in REL_SPECS:
        record = driver.execute_query(
            f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c", database_=database
        ).records[0]
        rel_counts[rel] = record["c"]
        print(f"    {rel:<10} {record['c']:>4} 条关系")
    print(f"    合计: {sum(label_counts.values())} 个节点 / {sum(rel_counts.values())} 条关系")

    log("[4]", "验证：业务查询抽查")
    demo_queries = [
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
            "客户 C001 的工单时间线",
            "MATCH (c:Customer {customer_id: 'C001'})-[:SUBMITTED]->(t:Ticket)-[:ABOUT]->(p:Product) "
            "RETURN t.ticket_no AS 工单, t.created_at AS 时间, p.product_name AS 商品, t.status AS 状态 "
            "ORDER BY t.created_at",
        ),
    ]
    for title, query in demo_queries:
        print(f"    -- {title} --")
        for record in driver.execute_query(query, database_=database).records:
            print("      " + " | ".join(str(value) for value in record.values()))


def wipe_demo_data(driver, database: str) -> None:
    for label in DEMO_LABELS:
        driver.execute_query(f"MATCH (n:{label}) DETACH DELETE n", database_=database)
    log("[+]", f"已清空示例标签: {', '.join(DEMO_LABELS)}")


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description="从表单构建图数据库的完整示例")
    parser.add_argument("--uri", default="bolt://127.0.0.1:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default="")
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--wipe", action="store_true", help="导入前清空本示例的 8 类标签节点")
    parser.add_argument("--export", action="store_true", help="导出拆分后的分表 CSV 到 data/derived/")
    args = parser.parse_args()

    rows = read_form()
    split = split_nodes_rels(rows)
    if args.export:
        export_derived(split)

    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    try:
        try:
            driver.verify_connectivity()
        except AuthError:
            raise SystemExit(
                "连接失败：用户名或密码不对。\n"
                "  练习库的密码是 tutorial123；本机课程图谱的密码在项目 .env 的 NEO4J_PASSWORD。"
            )
        except ServiceUnavailable as exc:
            raise SystemExit(
                f"连接失败：{args.uri} 上没有可用的 Neo4j。\n"
                "  要用练习库的话，先在终端启动它：\n"
                "    docker run -d --name neo4j-graph-tutorial -p 17690:7687 -p 17475:7474 "
                "-e NEO4J_AUTH=neo4j/tutorial123 neo4j:5.26-community\n"
                "  再运行：--uri bolt://127.0.0.1:17690 --password tutorial123"
            ) from exc
        log("[3]", f"已连接 {args.uri}")
        if args.wipe:
            wipe_demo_data(driver, args.database)
        create_constraints(driver, args.database)
        log("[3]", "导入数据（MERGE = 有则复用、无则新建，可重复执行）")
        import_tickets(driver, args.database, split["nodes"]["Ticket"])
        for label in ["Customer", "Product", "Brand", "Category", "IssueType", "Tag", "Agent"]:
            import_nodes(driver, args.database, label, split["nodes"][label])
        for rel, rel_rows in split["rels"].items():
            import_rels(driver, args.database, rel, rel_rows)
        verify(driver, args.database)
        log("完成", "图数据库构建完毕。可用 Neo4j Browser 打开 http://localhost:7474 可视化查看。")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
