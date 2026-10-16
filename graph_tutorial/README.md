# 从一张表单到图数据库：完整实战教程

示例场景：客服工单分析图谱。
输入是一张普通的客服工单登记表（50 条编造数据），输出是一个可以直接查询的 Neo4j 图数据库。
配套脚本 `build_graph.py` 可一键跑通全流程，本教程里的数字都是实际跑出来的结果。

---

## 快速开始

```powershell
# 1) 起一个单独的练习库（不要动你本机 7687 上的课程知识图谱）
docker run -d --name neo4j-graph-tutorial -p 17690:7687 -p 17475:7474 -e NEO4J_AUTH=neo4j/tutorial123 neo4j:5.26-community

# 2) 跑建图脚本（你项目 .venv 里已装好 neo4j 驱动）
D:\Python-Project\llm_customer_service\.venv\Scripts\python.exe graph_tutorial\build_graph.py --uri bolt://127.0.0.1:17690 --password tutorial123 --export

# 3) 数据体检（只读）：对账 + 卫生检查 + 业务抽查一次跑完
D:\Python-Project\llm_customer_service\.venv\Scripts\python.exe graph_tutorial\check_graph.py

# 4) 浏览器可视化查看：http://localhost:17475/browser
# 5) 想清空示例数据重跑：加 --wipe 参数
# 6) 练习完清理：docker rm -f neo4j-graph-tutorial
```

## 全流程一图看懂

```
 表单 tickets.csv (50 行 x 15 列)
   │  ① 读表：校验表头、逐列理解含义
   ▼
 原始行数据
   │  ② 列分类：主键 / 普通属性 / 引用实体 / 多值列 / 枚举
   ▼
 图模型（白板上的节点和关系）
   │  ③ 清洗：去空白、拆多值、统一时间格式、冲突检测
   │  ④ 拆分：每一行 → 1 个事件节点 + 若干共享实体 + 关系
   ▼
 分表 CSV（data/derived/，8 张节点表 + 7 张关系表）
   │  ⑤ 建唯一约束（主键）→ ⑥ 导入（MERGE + UNWIND，幂等可重跑）
   ▼
 图数据库 ◀── ⑦ 验证：数量对账 + 业务查询抽查
```

## 第 0 步：拿到表单，先问四个问题

1. **每行的"主角"是什么？** 工单表里一行 = 一张工单 → 主角是 `Ticket`（事件节点）
2. **哪些列是编号（唯一标识）？** 工单编号、客户ID、商品编码 → 将来建唯一约束的"主键"
3. **哪些列的值会跨行重复出现？** 客户、商品、品牌、客服…… → 这些值要变成**共享节点**
4. **哪些列是"一格多值"？** 问题标签 "加急,需回访" → 要拆开

## 第 1 步：认识每一列（列分类）

| 列 | 示例 | 判定 | 归宿 |
|---|---|---|---|
| 工单编号 | T20260920001 | 本行主键 | `(:Ticket {ticket_no})` |
| 客户ID | C001 | 引用主键 | `(:Customer {customer_id})` 的键 |
| 客户姓名 / 客户等级 | 王芳 / 黄金 | 客户自身属性 | Customer 节点属性 |
| 商品编码 | P001 | 引用主键 | `(:Product {product_code})` 的键 |
| 商品名称 / 商品单价 | 星驰X5 Pro… / 2999 | 商品属性 | Product 节点属性 |
| 品牌 | 星驰 | 会被很多商品共享，将来还会挂官网、logo 等属性 | **节点** `(:Brand)` |
| 商品类别 | 手机 | 同上 | **节点** `(:Category)` |
| 问题类型 | 物流延迟 | 会反复出现、要做统计排行 | **节点** `(:IssueType)` |
| 问题标签 | "加急,需回访" | 一格多值 | **拆**成 `(:Tag)` + 多条 HAS_TAG |
| 处理客服 | 林悦 | 会被很多工单共享 | **节点** `(:Agent)` |
| 处理状态 | 已解决 | 低基数枚举、没有附加属性 | **保持属性** `Ticket.status` |
| 创建时间 | 2026-09-20 09:12 | 时间 | `Ticket.created_at`（Neo4j datetime 类型） |
| 问题描述 | 下单三天仍未发货 | 自由文本 | `Ticket.description`（将来做全文检索用） |

三条判定口诀：

- 有编号、会被反复引用、自己还要长属性 → **节点**
- 只是主角的普通描述 → **属性**
- 低基数枚举（状态、等级）→ **先做属性**，只有需要给它挂属性/关系时才升级成节点

## 第 2 步：设计图模型

```
                       ┌──────────────── 属性: status / created_at / description
                       ▼
 (:Customer) ──SUBMITTED──▶ (:Ticket) ──ABOUT──────▶ (:Product) ──BELONGS_TO──▶ (:Brand)
                              │  │                    └──IN_CATEGORY──▶ (:Category)
                              │  └──HANDLED_BY──▶ (:Agent)
                              ├─────OF_TYPE────▶ (:IssueType)
                              └─────HAS_TAG────▶ (:Tag)
```

设计时想清楚三件事：

- **一行数据 = 一个事件节点 + 从它出发的引用关系**（星型结构，后续任何统计都从 Ticket 出发）
- **方向约定**：统一"事件 → 引用"、"子 → 父"（SUBMITTED、BELONGS_TO）。全库方向一致，写查询不用猜
- **关系命名**：动词大写，一看就懂（ABOUT、HANDLED_BY）；一个关系只表达一件事

## 第 3 步：清洗（表单里故意埋了 6 处坑）

这份示例表单不是"干净"的，就是为了让你练手。脚本会全部识别并打印处理记录：

| 工单 | 坑 | 处理方式 |
|---|---|---|
| T20260921007 | 商品名称尾部有空格 | strip() |
| T20260924014 | 品牌 "星驰 " 尾部空格 | strip() |
| T20260924015 | 标签 "补偿申请, 需回访" 分隔符带空格 | 统一切分 + 去空白 |
| T20260926021 | 同一客户姓名两种写法："周 婷" vs "周婷" | 检测不一致 → 告警，以首次为准（键是 ID，不受影响） |
| T20260927023 | 品牌 "声悦"（全角空格结尾）而且**填错了**（P007 的真品牌是岚风） | 检测冲突 → 告警，以首次出现为准 |
| T20261008048 | 标签 "情绪激动，媒体曝光,已升级" 全角/半角逗号混用 | 按 `[,，]` 统一切分为 3 个标签 |

原则：清洗必须**修正 + 留痕**——每一步改动都打日志，绝不悄悄改数据。真实项目里这些日志应该进监控。

## 第 4 步：拆分（一行数据 → 节点 + 关系）

以 T20260921007（赵蕾，P009，物流延迟，无标签）为例，这一行会写：

- 节点 5 个：`Customer C007`、`Ticket T20260921007`、`Product P009`、`IssueType 物流延迟`、`Agent 高翔`
  （客户/商品/问题类型/客服可能已存在，MERGE 会复用，不会重复建）
- 关系 4 条：`SUBMITTED`、`ABOUT`、`OF_TYPE`、`HANDLED_BY`
- 如果这行还有 2 个标签 → 再多 2 条 `HAS_TAG`

50 行拆完的产物在 `data/derived/`（`--export` 生成）：
8 张节点表（`nodes_*.csv`）+ 7 张关系表（`rels_*.csv`，两列：from / to）。

## 第 5 步：先建约束，再导入

```cypher
CREATE CONSTRAINT customer_customer_id_unique IF NOT EXISTS
FOR (n:Customer) REQUIRE n.customer_id IS UNIQUE
```

脚本会为 8 类节点的"主键"都建上唯一约束。为什么必须先建：

- 阻止重复节点写入（MERGE 之外的第二道保险）
- 如果有人拿"名称"当键导入且清洗没做好，约束会当场报错，而不是悄悄污染图谱
- **反面教材**：你本机那份课程 dump 里，电商节点一个约束都没有 → "大 家 电"、"手机一级1"、"二级手机2" 这类脏数据就是那么进来的

## 第 6 步：导入数据的两种写法

### 方案 A（推荐）：Python 驱动 + UNWIND 批量 MERGE

`build_graph.py` 用的就是这种，核心语句：

```python
driver.execute_query(
    "UNWIND $rows AS row "
    "MERGE (n:Product {product_code: row.product_code}) "
    "SET n.product_name = row.product_name, n.price = row.price",
    rows=rows, database_="neo4j",
)
```

- `MERGE` 用**主键**匹配：存在就复用，不存在就新建
- `SET` 更新其余属性
- `UNWIND` 把整批数据一次性送进去（50 条一批；生产环境建议 1000~10000 条一批）
- 顺序必须是：**先节点、后关系**（关系需要两端节点都已存在）

### 方案 B：纯 Cypher 的 LOAD CSV（不写代码时）

```cypher
LOAD CSV WITH HEADERS FROM 'file:///nodes_customer.csv' AS row
MERGE (c:Customer {customer_id: row.customer_id})
SET c.name = row.name, c.level = row.level;

LOAD CSV WITH HEADERS FROM 'file:///rels_submitted.csv' AS row
MATCH (c:Customer {customer_id: row.from})
MATCH (t:Ticket {ticket_no: row.to})
MERGE (c)-[:SUBMITTED]->(t);
```

要点：CSV 要放到 Neo4j 的 import 目录；同样是"先约束 → 再节点 → 最后关系"。

### 幂等性

MERGE 让整个脚本可以随便重跑：第二次执行后仍然是 105 个节点 / 248 条关系（实测），不会翻倍。

## 第 7 步：验证

### 数量对账（实测结果）

| 项目 | 数量 | 说明 |
|---|---|---|
| 表单行数 | 50 | 一行一张工单 |
| Ticket | 50 | 一行一个事件节点 |
| SUBMITTED / ABOUT / OF_TYPE / HANDLED_BY | 各 50 | 每行都有的 4 类关系 |
| Customer / Product | 12 / 12 | 多行共享去重后的结果 |
| Brand / Category / IssueType | 6 / 6 / 6 | 从商品和工单中提取 |
| Tag / Agent | 8 / 5 | 标签来自多值列拆分 |
| HAS_TAG | 24 | 21 行带标签，其中 1 行 2 个、1 行 3 个 |
| BELONGS_TO / IN_CATEGORY | 各 12 | 每个商品各一条 |
| **合计** | **105 节点 / 248 关系** | 50+12+12+6+6+6+8+5 = 105 |

对账技巧：**每类关系的预期条数要能从表单行数推出来**（每行 4 条固定的 + 商品维表 2×12 条 + 标签条数），推不出来就说明拆分逻辑有 bug。

### 业务查询抽查

```cypher
// 问题类型排行
MATCH (:Ticket)-[:OF_TYPE]->(it:IssueType)
RETURN it.issue_type, count(*) AS 工单数 ORDER BY 工单数 DESC;

// 客户 C001 的全部工单 + 商品
MATCH (c:Customer {customer_id: 'C001'})-[:SUBMITTED]->(t:Ticket)-[:ABOUT]->(p:Product)
RETURN t.ticket_no, t.created_at, p.product_name, t.status ORDER BY t.created_at;

// 抽查多值列拆得对不对（应返回 3 个标签）
MATCH (t:Ticket {ticket_no: 'T20261008048'})-[:HAS_TAG]->(tag:Tag)
RETURN collect(tag.tag_name);

// 看整体结构
CALL db.schema.visualization();
```

以上验证已打包成只读脚本 `check_graph.py`：连接 / 约束 / 数量对账 / 关系方向 / 数据卫生 / 业务抽查一次跑完，最后给出结论和退出码（全部通过 = 0）。它默认就指向练习库（`bolt://127.0.0.1:17690` + `tutorial123`），直接运行即可：

```powershell
D:\Python-Project\llm_customer_service\.venv\Scripts\python.exe graph_tutorial\check_graph.py
```

## 第 8 步：日常维护

- **增量更新**：新工单追加到 `tickets.csv` 后重跑脚本即可（MERGE 不会产生重复）；如果新旧数据冲突，脚本会打印冲突记录
- **修改数据**：改 CSV 重跑，或直接在 Cypher 里 SET
- **删除数据**：`MATCH (n:Ticket {ticket_no: 'xxx'}) DETACH DELETE n`（示例脚本的 `--wipe` 只清自己 8 类标签，不动库里其他数据）
- **备份 / 迁移**：`neo4j-admin database dump` 导出、`neo4j-admin database load` 导入——你 10 月 1 号把课程图谱导进本机，用的就是这个

## 接上 GraphRAG（呼应你项目里的 information_retrieval.py）

这张图建成后可以直接当 GraphRAG 的"事实库"：

1. **检索入口**：带名称属性的节点（Customer / Product / Brand / Ticket…）就是 `information_retrieval.py` 里 `optional_label` 的角色
2. **补检索层**：给要参与检索的标签加 `embedding`（bge 向量）+ `fulltext`（jieba 分词）属性，然后建 `xxx_vector` / `xxx_fulltext` 索引——就是你项目 `create_indexing.py` 干的事
3. **问答**：LLM 识别入口节点 → 混合检索定位 → 生成 Cypher → 查图得答案，即 `GraphRAG.search()` 的流程

## 常见坑速查

1. 中文 CSV 统一用 UTF-8；被 Excel 打开过的文件可能带 BOM 或变编码，读的时候用 `utf-8-sig`
2. 空值和空字符串先统一处理，别让 `""` 变成节点属性
3. 导入前先查主键重复（脚本会 fail fast 直接报错）
4. 能用编号做键就别用名称——空格、错别字、全角半角都会坑你
5. 不做清洗直接入库 → "大 家 电"式脏数据
6. 不建约束 → 重复节点/关系悄悄长出来
7. 关系导入必须在节点之后，否则 MATCH 不中，关系静默丢失
8. 时间别用字符串存，用 `datetime()`；否则排序、范围查询都会错
9. 低基数枚举不要全做成节点，节点数会爆炸、查询变绕
10. 大批量导入要分批（UNWIND + 批大小），一次全塞会爆内存

## 文件清单

| 文件 | 说明 |
|---|---|
| `data/tickets.csv` | 50 条编造的客服工单表单（含 6 处故意埋的脏数据） |
| `build_graph.py` | 端到端建图脚本（读表→清洗→拆分→约束→导入→验证） |
| `check_graph.py` | 只读体检脚本：对账 + 卫生检查 + 业务抽查，可重复执行 |
| `data/derived/` | 脚本拆分出的 15 张分表（8 节点表 + 7 关系表） |
| `README.md` | 本文档 |
