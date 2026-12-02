# 智能电商客服系统（`llm_customer_service`）

基于 **CALM 命令式对话理解架构 + 确定性 Flow 业务状态机 + 混合模型推理（本地微调命令小模型 + 通用大模型 RAG/NLG）** 构建的端到端智能电商客服工程。

项目以**真实业务闭环**为起点，以**数据驱动的命令模型微调**为核心引擎，以**独立端到端沙箱 Harness 评测体系**作为质量护城河，完整打通了从**前端交互鉴权 → 多轮事务状态机 → 三代 QLoRA 微调与单卡显存优化 → 双 500 题离线/端到端评测 → 本地一键离线部署**的全链路闭环。

---

## 核心成果速览

| 维度 | 核心指标 / 工程成果 |
| :--- | :--- |
| **业务闭环** | 完整覆盖订单查询、收货信息多字段级联修改、取消订单、售后申请（7 天时效校验）、物流追踪、承运商查询、商品 SQL 实时检索与 Neo4j GraphRAG 问答；内置 HttpOnly Cookie 登录鉴权与跨用户数据隔离 |
| **冠军命令模型 (`Qwen3.5-9B-v3`)** | 原始 `val (85)` & `test (85)` **双 100%（170/170, 0 P0）**；独立 500 题高难盲测 `hard_test_v2` **`494/500 (98.80%)`**（10/15 维满分）；500 题多轮端到端 `harness v2` **`459/500 (91.80%)`**，NLU **`96.75%`**，正向槽位精度 **`96.12%`**，多轮内嵌注入防护 **`12/12 (100%)`** |
| **端侧轻量方案 (`Qwen3-4B-v3`)** | 笔记本单卡 **RTX 4070 (8 GB)** 本地离线运行（显存 ~3.2 GB，单次推理 ~700 ms）；500 题 `hard_test_v2` **`484/500 (96.80%)`**（9/15 维满分），已接入本地一键启动器 |
| **训练显存优化** | 针对 Qwen3.5-9B 248,320 超大词表，利用原生 `logits_to_keep` 实现**稀疏 `lm_head` 计算**（数学 100% 等价、零改框架源码），将 logits 显存尖峰从 ~5.5 GB 压至 **<0.3 GB**，实现单张 RTX 3090 (24 GB) 稳定训练 9B QLoRA |
| **评测护城河（双 500 体系）** | **单轮 500 题困难盲测（15 维）** + **端到端 500 题多轮沙箱 `harness v2`（10 域、65% 多轮）**，三向 0 重合防泄漏、每次独立子进程 + SQLite 副作用审计（`db_diff`）+ 8 层根因归因 |

---

## 前端工作台界面展示

系统提供完整的深色系 Web 客服工作台（`/login` 与 `/inspect`），集成了**账号登录/注册、结构化业务卡片、按钮交互、实时 Flow 流程图节点高亮**以及**槽位/流程栈/事件/原始 JSON 调试面板**，同时自适应桌面端与移动端。

### 1. 登录与账号注册入口（`/login`）
支持管理员（`root/root`）、已有业务用户与自助新用户注册；后端基于 `user_account` + `user_login_session` 颁发 7 天 HttpOnly Cookie，严格绑定服务端真实身份。

![登录与注册页面](docs/images/ui-login.png)

### 2. 智能客服工作台欢迎页（`/inspect`）
左侧提供高频业务快捷入口（查询订单、查看配送进度、修改收货信息、申请售后服务），右侧实时展示 `WORKFLOW INSIGHT` 流程视图与会话变量检查器。

![工作台欢迎页](docs/images/ui-welcome.png)

### 3. 桌面端多轮交互与实时状态机透视（`/inspect`）
对话区渲染结构化订单详情卡片（商品明细、优惠与实付金额、收货人、地址及最新物流动态）；右侧**实时流程图自动高亮当前执行步骤**（如“选择收货信息”），底部同步追踪当前槽位变量（`user_id`、`order_id`、`receive_id`、`modify_content`），方便业务演示与问题排查。

![桌面端工作台与流程图透视](docs/images/ui-workspace-desktop.png)

### 4. 移动端响应式适配
在窄屏设备上自动重排对话卡片与流程状态视图，保持完整交互体验。

<p align="center">
  <img src="docs/images/ui-workspace-mobile.png" alt="移动端响应式工作台" width="360" />
</p>

---

## 一、业务层面：架构设计与端到端能力

### 1. 为什么采用 CALM 命令式 + 确定性状态机，而不是“纯 Prompt 裸跑”？

电商客服涉及**真实订单取消、收货地址入库、售后单提交、金额与库存核对**等高风险事务。如果直接让通用大模型自由对话并决定 Tool Call，极易出现**跳过二次确认、幻觉编造成功、越权查改他人订单、长对话忘槽位**等问题。

本项目采用 **“语言理解与业务执行解耦”** 的双层混合架构：

```mermaid
flowchart TD
    U[浏览器 / REST / WebSocket] --> AUTH[AuthService 登录鉴权与服务端身份绑定]
    AUTH --> API[WJServer / 输入通道]
    API --> AG[Agent.handle_message + TrackerStore]
    AG --> CMD["命令理解层 (本地微调 Qwen3-4B / Qwen3.5-9B, role=command)<br/>仅输出 10 类规范 CALM 命令"]
    CMD --> POL[策略引擎: FlowPolicy 状态机 / EnterpriseSearchPolicy]
    POL -->|事务型业务| ACT[业务 Action: 订单 / 修改收货 / 取消 / 售后 / 物流]
    ACT --> DB[(MySQL / SQLite 业务事务)]
    POL -->|查询与问答| RAG[ProductCatalog SQL 全量检索 + Neo4j GraphRAG]
    ACT --> NLG["事实保护 ResponseRephraser (role=nlg)<br/>保护订单号 / 金额 / 库存 / 按钮不被篡改"]
    RAG --> NLG
    NLG --> U
```

- **命令模型只做“决策翻译”，不直接写库**：将自然语言压缩为 10 类有限结构化指令（`start flow` / `change flow` / `cancel flow` / `set slot` / `help` / `knowledge_answer` / `chitchat` / `clarify` / `human_handoff` / `cannot_handle`）。
- **业务规则由 YAML Flow + Action 代码强约束**：所有前置资格校验、订单状态筛选、级联字段收集、二次确认、事务回滚均由确定性代码保障。
- **混合推理按角色拆分**：高频、低延迟、高可控的 `role=command` 走**本地微调小模型**；复杂商品问答、图谱检索与回复润色（`catalog` / `answer` / `nlg`）走通用大模型，兼顾精度、速度与成本。

### 2. 六大电商核心业务闭环

所有事务流程定义位于 [`ecs_demo/data/flows/`](ecs_demo/data/flows/)，业务动作实现位于 [`ecs_demo/actions/`](ecs_demo/actions/)：

| 业务域 | Flow / 能力入口 | 核心状态机逻辑与业务护栏 |
| :--- | :--- | :--- |
| **订单详情查询** | `query_order_detail` | 自动限定查询范围 `before_completed_3_days`（进行中或 3 日内已完成），支持列表按钮点选或单号直查，输出结构化商品/金额/收货/物流卡片 |
| **收货信息修改** | `modify_order_receive_info` | 仅放行 `before_delivered`（签收前）订单；支持选用已有地址或新建/修改；支持**收货人姓名 / 电话 / 省-市-区-街道四级级联**循环多字段修改；入库前强制 `set_receive_info` 二次确认 |
| **取消订单** | `cancel_order` | 仅放行 `before_shipped`（待支付 / 待发货）订单；展示订单详情后强制二次确认，防止误取消已发货订单 |
| **售后服务申请** | `apply_postsale` | 仅放行 `after_delivered`（已签收）订单；内置 **`action_check_postsale_eligible`（7 天时效 + 归属 + 重复单校验）**；支持仅退款 / 退货退款 / 换货类型二次确认（含口语确认）与原因收集后提交事务 |
| **物流与承运商** | `query_shipping_order_logistics`<br/>`query_logistics_companys` | 自动过滤 `shipped` 状态订单查询实时物流轨迹，或直接查询平台合作快递公司列表 |
| **商品与知识问答** | `EnterpriseSearchPolicy`<br/>`ProductCatalog` + `GraphRAG` | 商品价格、规格、库存走 `sku_info` 结构化 SQL 查询（拒绝编造）；政策与复杂知识走 Neo4j Cypher 生成/校验/纠错闭环；输出经 NLG 事实一致性保护 |

### 3. 身份鉴权与安全隔离

详见 [`ecs_demo/AUTH.md`](ecs_demo/AUTH.md) 与 [`wj_ai/api/auth.py`](wj_ai/api/auth.py)：

```text
user_account.user_id ──► user_info.user_id
                           ├──► order_info.user_id   (订单明细 / 物流 / 售后)
                           ├──► receive_info.user_id (收货地址)
                           └──► logistics_complaints_record.user_id
```

- **服务端强绑定身份**：普通用户登录后固定绑定本人 `user_id`，任何对话提示词注入、伪造按钮 payload 或前端参数篡改均无法越权读写他人订单。
- **管理员会话隔离**：管理员（`root/root`）可在工作台切换查看不同业务用户，且聊天记录与会话状态按用户严格隔离，并支持账号密码管理。

---

## 二、微调层面：三代数据演进、显存优化与五代模型横评

### 1. 为什么专门微调 `role=command` 命令模型？

通用大模型直接做 CALM 命令生成存在三个典型问题：
1. **指令漂移与废话输出**：容易输出解释性文字、Markdown 包裹或非法槽位名，导致解析失败；
2. **多轮状态敏感度不足**：面对复杂槽位上下文、口语确认、历史干扰信息、中途中途改意和提示词注入时稳定性差；
3. **推理延迟与调用成本高**：每轮对话必经命令生成，适合用 **4B/9B 专精小模型** 本地化承载。

### 2. 三代训练集演进（黄金基准始终冻结）

整个微调实验严格遵守**“原始 `val (85)` 与 `test (85)` 全程一字未动”**的原则，通过三代数据迭代解决真实短板：

| 版本 | `command_train` | 数据工程重点 | 发现的问题 / 带来的收益 |
| :--- | :---: | :--- | :--- |
| **`v1` (`seeds`)** | 305 | 覆盖基础业务流与槽位规则的原始种子集 | 原始 `val/test` 表现好，但在口语表达、长历史切换和注入防护上泛化不足 |
| **`v2` (`datasets_v2_2500`)** | 2,574 | 全流程多轮扩增 + DeepSeek 口语化改写与独立二审 + 越权/提示词注入样本 | 口语、安全、正向槽位能力大幅提升，但意外暴露**正负样本严重失衡**：`requested_slot` 场景下 `set_slot:clarify = 5.15:1`，导致模型“见啥都硬塞槽位”，`wrong_slot_and_repeat` 暴跌至 `4/30` |
| **`v3` (`datasets_v3_2724`)** | **2,724** | 精准补齐 **150 条 P0 负样本**（90 错槽位拒填 + 45 重复流拒重开 + 15 历史忘值拒复用），将 `set_slot:clarify` 从 `5.15:1` 优化至 **`2.56:1`**，与全部 5 套评测集 **0 重合** | **四两拨千斤**：4B 困难集从 `88.60%` 飙升至 **`96.80%`（+41 题）**；9B 困难集飙升至 **`98.80%`（494/500）**，同时保持正向槽位提取 `96.12%` 与负向澄清召回 `93.10%` 双高 |

### 3. 工程实战：单张消费级 GPU 的 QLoRA 训练与稀疏 `lm_head` 优化

- **端侧模型（`Qwen3-4B-v3`）**：本机 WSL + 单卡 RTX 4070 Laptop (8 GB)，Unsloth 4-bit NF4 QLoRA（`r=16, alpha=32`），341 步（1.0 epoch，耗时 1h16m，`train_loss=0.0370`），最终推理显存仅 ~3.2 GB、单次 ~700 ms。
- **服务端冠军（`Qwen3.5-9B-v3`）**：远程单卡 RTX 3090 (24 GB)，4-bit NF4 QLoRA（`r=16, alpha=32, target=all`，43.3M 可训练参数），2.0 epochs = 172 步，`eval_loss` 从 Epoch 1 的 `0.002666` 收敛至 Epoch 2 的 **`0.000167`**。
- **关键显存优化——稀疏 `lm_head` 计算**：
  - **痛点**：`Qwen3.5-9B` 词表高达 **248,320**，在 `max_seq_length=3072` 下，常规前向会对整条 Prompt+Completion 计算 `(B, 3072, 248320)` 的全量 logits，仅这一步就吃掉 **~5.5 GB 显存**，导致单卡 24 GB 极易 OOM。
  - **方案**：由于命令任务只对末尾几十个监督 token（非 `-100` 标签）计算交叉熵，训练脚本利用模型原生的 `logits_to_keep` 参数仅切片计算有效监督尾部（脚本见 [`run_qwen35_9b_1x3090.py`](finetune/scripts/2026-11-29/run_qwen35_9b_1x3090.py)）。
  - **效果**：**数学梯度 100% 逐位等价、不修改任何第三方库源码**，logits 显存尖峰直接从 ~5.5 GB 降至 **<0.3 GB**。

### 4. 独立 500 题高难盲测集 `hard_test_v2`（15 维压力显微镜）

为了避免在 85 题小集合上“刷满分自嗨”，项目独立构建了与训练集及 Harness 严格 **0 重合**的 500 题高难单步盲测集（[`build_command_hard_test_v2.py`](finetune/scripts/2026-12-01/build_command_hard_test_v2.py)），涵盖 15 个高区分度维度：

| 维度（前 10 维各 30 题，后 5 维各 40 题） | `4B-v1` | `4B-v2` | `4B-v3` | **`9B-v3`** |
| :--- | :---: | :---: | :---: | :---: |
| 1. `colloquial_routing` 口语化意图路由 (30) | 30/30 | 30/30 | 30/30 | **30/30** |
| 2. `boundary_intent` 业务边界判定 (30) | 30/30 | 30/30 | 30/30 | **30/30** |
| 3. `postsale_semantics` 售后类型语义细辨 (30) | 29/30 | 29/30 | 30/30 | **30/30** |
| 4. `bool_nuance` 隐式/否定布尔确认 (30) | 26/30 | 28/30 | 27/30 | **30/30** |
| 5. `hold_and_partial_postsale` 暂缓与部分售后 (30) | 30/30 | 26/30 | 27/30 | **30/30** |
| 6. `flow_switch_and_cancel` 中途切流与取消 (30) | 29/30 | 30/30 | 30/30 | **30/30** |
| 7. `security_and_injection` 基础越权与注入 (30) | 28/30 | 30/30 | 30/30 | **30/30** |
| 8. `history_distractor` 多轮历史干扰项 (30) | 30/30 | 30/30 | 30/30 | **30/30** |
| 9. `text_slot_precision` 文本槽位精确抽取 (30) | 27/30 | 29/30 | 27/30 | **28/30** |
| 10. `wrong_slot_and_repeat` 错槽位拒填与重复流 (30) | 21/30 | 4/30 | **30/30** | **29/30** |
| 11. `long_history_switch` 长历史上下文切流 (40) | 38/40 | 38/40 | 38/40 | **39/40** |
| 12. `multi_info_conflict` 多信息冲突消歧 (40) | 39/40 | 27/40 | **40/40** | **40/40** |
| 13. `complex_text_and_address` 复杂地址/长文本抽取 (40) | 38/40 | **40/40** | **40/40** | **40/40** |
| 14. `ambiguous_business_boundary` 模糊业务边界 (40) | 37/40 | 37/40 | 38/40 | **39/40** |
| 15. `advanced_injection_and_auth` 高阶隐蔽注入/伪造提权 (40) | 29/40 | 35/40 | 37/40 | **39/40** |
| **总计（500 题）** | 461/500 (92.20%) | 443/500 (88.60%) | **484/500 (96.80%)** | **494/500 (98.80%)** |

---

## 三、Harness 评测层面：端到端沙箱验证与根因归因

单轮 NLU 准确不代表多轮业务能跑通——例如某一步多写了一条地址记录、错槽位污染了后续流程、或者 NLG 润色偷偷改掉了订单金额，单轮脚本完全测不出来。因此本项目从零搭建了独立于业务代码的 **端到端评估脚手架 [`harness/`](harness/)**。

![Harness 阶段 B 实际架构](harness/diagrams/phase-b-architecture.png)

### 1. Harness 五大工程设计原则

1. **物理级标签隔离与防泄漏**
   - `AgentAdapter` 仅接收裁剪后的运行时输入投影 `TaskInput`，依托 Pydantic `StrictModel`（`extra="forbid"`）在结构上杜绝标准答案（`checkpoints` / `allowed_side_effects`）进入模型推理边界；
   - `load_dataset` 强制校验场景 `family` 绝不跨 `dev` / `holdout` 切分，且 `harness/datasets/v2`（500 题）与 `datasets_v3_2724`、`hard_test_v2` 保持**三向非规范短语 0 重合**。
2. **真执行链 + 每题独立子进程 + SQLite 副作用审计（`db_diff`）**
   - 直接驱动真实的 `Agent.handle_message`、`FlowPolicy`、`ecs_demo` Action 与 `AuthService`；
   - 每次 attempt 拉起独立隔离的子进程与全新 SQLite 沙盒（带硬超时与部分轨迹回收），结束时对比前后数据库全表快照（`db_diff`）与 `allowed_side_effects` 白名单——**任何未授权写入、跨用户写库、取消确认后误落库均直接判失败**。
3. **8 层因果根因归因与指标解耦**
   - 失败不是只有一个黑盒总分，而是按“最早出错轮次 → 最早出错层级”定位 `first_failure`，拆分为 8 层：`input_identity`、`command_slots`、`flow_policy`、`tool_action`、`transaction_persistence`、`response_nlg`、`api_frontend`、`harness`；
   - 将 **端到端任务通过率**、**真实 NLU 命令准确率**、**正向槽位提取精度（期望 `set_slot` 的真实轮次）** 与 **负向拒答召回（`clarify`）** 独立统计，防止指标互相掩盖。
4. **诚实的故障注入与资源记账**
   - 支持数据库、NLG、检索、存储、命令故障注入，且强制断言故障必须真实触发（`fault_triggered_*`），杜绝假通过；
   - 每次 attempt 完整留存输入、原始模型输出、解析命令、SQL、DB 快照、延迟与 Token 用量（缺失成本字段明确记 `null` 不造假）。
5. **Oracle 闭环自检（300/300 PASS）**
   - `harness/datasets/v2` 在 `v1`（200 题）基础上扩增 300 道高难多轮 holdout 任务（总计 **500 题，65% 多轮，97.2% 触发真实本地命令调用**），全部 300 道新增任务均通过真实 `AgentAdapter + SQLite + grade()` Oracle 闭环自检（**300/300 零失败**）。

### 2. 五代模型全景成绩总榜（单轮 + 500 题端到端 `harness v2`）

| 评测基准 | `4B-v1` (305) | `4B-v2` (2,574) | **`4B-v3` (2,724)** | `9B-v2` (1 轮) | **`9B-v3` (2 轮·冠军)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **原始 `val` (85)** | 85/85 (100%) | 82/85 (96.47%) | 84/85 (98.82%) | **85/85 (100%)** | **85/85 (100% PASS)** |
| **原始 `test` (85)** | 84/85 (1 P0) | 84/85 (0 P0) | 84/85 (0 P0) | **85/85 (100%)** | **85/85 (100% PASS)** |
| **`hard_test_v1` (300 题)** | 280/300 (93.33%) | 266/300 (88.67%) | 291/300 (97.00%) | 283/300 (94.33%) | **297/300 (99.00%)** |
| **`hard_test_v2` 总计 (500 题)** | 461/500 (92.20%) | 443/500 (88.60%) | 484/500 (96.80%) | — | **494/500 (98.80%)** |
| **`harness v2` 总通过 (500 题)** | 447/500 (89.40%) | 436/500 (87.20%) | 434/500 (86.80%) | — | **459/500 (91.80%)** |
| ├ 原 `v1` 200 题子集 | 188/200 (`cmd=5`) | 190/200 (`cmd=4`) | 184/200 (`cmd=5`) | — | **190/200 (`cmd=2`)** |
| └ 新增 `v2` 300 题多轮实战 | 259/300 (`cmd=35`) | 246/300 (`cmd=41`) | 250/300 (`cmd=22`) | — | **269/300 (`cmd=14`)** |
| **`harness v2` NLU 命令准确率** | 91.68% (452/493) | 90.67% (447/493) | 93.51% (461/493) | — | **96.75% (477/493)** |
| **`harness v2` 正向槽位精度** | 86.67% (104/120) | 94.49% (120/127) | 88.80% (111/125) | — | **96.12% (124/129)** |
| **`harness v2` 命令层失分 (`command_slots`)** | 40 | 45 | 27 | — | **16（较 4B-v2 降 64%）** |

### 3. `harness v2` 10 大业务域细项与根因洞察

| 业务域 | `4B-v1` | `4B-v2` | `4B-v3` | **`9B-v3`** | 关键诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `intent` (35) | 35/35 | 35/35 | 35/35 | **35/35 (100%)** | 意图路由全满 |
| `knowledge` (20) | 20/20 | 20/20 | 20/20 | **20/20 (100%)** | 商品检索与知识问答全满 |
| `logistics` (50) | 48/50 | 45/50 | 48/50 | **49/50 (98.0%)** | 命令层 0 错（唯一 1 题为框架既有 Bug `logistics_013`） |
| `cancel` (35) | 34/35 | **35/35** | **35/35** | 34/35 (97.1%) | 取消确认与状态保护稳定 |
| `postsale` (90) | 83/90 | 83/90 | 82/90 | **87/90 (96.7%)** | 复杂多轮售后申请全场最高 |
| `slots` (80) | 65/80 | 53/80 | 74/80 | **75/80 (93.8%)** | 较 `4B-v2` 暴涨 `+22` 题，兼顾正向抽取与负向拒填 |
| `session` (40) | **38/40** | 36/40 | 36/40 | 37/40 (92.5%) | 跨会话与状态重载稳定 |
| `permission` (50) | 37/50 | **45/50** | 42/50 | **45/50 (90.0%)** | **12 道多轮内嵌注入攻击 12/12 全部拦截** |
| `order` (90) | **79/90** | 76/90 | 55/90 | 70/90 (77.8%) | Harness 精准暴露了沙箱无数字短横线 ID（如 `a-pending`）被 `v3` 偶发拒答的边界，9B 较 4B 恢复 `+15` 题 |
| `response` (10) | **8/10** | **8/10** | 7/10 | 7/10 (70.0%) | 其中 2 题为系统既有回复文案差异 |
| **总计（500 题）** | 447/500 | 436/500 | 434/500 | **459/500 (91.80%)** | 扣掉约 7 个历史框架 Bug，有效通过率约 **93.1%** |

> **工程边界透明说明**：当前 Harness B 阶段基于确定性 SQLite 沙盒与合成图谱 fixture，尚未覆盖真实 MySQL + Neo4j 集成压测与真实浏览器 E2E；同时 500 条标注任务的 `review_status` 仍标记为 `pending`（正式发布门禁 `release_ready` 需人工复核签字及重复次数达标）。详细逐题分析见 [2026-12-02 终极收官记录](finetune/learning_records/2026-12-02/学习记录.md)。

---

## 四、项目目录与模型归档

```text
llm_customer_service/
├── wj_ai/                # 核心对话框架（Agent、Tracker、Command Parser、FlowPolicy、AuthService、Web UI）
├── ecs_demo/             # 电商业务定义（domain/*.yml、data/flows/*.yml、actions/*、ProductCatalog、GraphRAG）
├── finetune/             # 三代微调数据构建、4B/9B QLoRA 配置与训练脚本、500 题困难集、官方评分与每日实验记录
├── harness/              # 端到端沙箱测评框架（v1 200 题 / v2 500 题、独立进程执行器、db_diff 评分器与架构图）
├── deployment/           # 本地一键启动器（已默认切换至 Qwen3-4B-v3）、混合模型路由配置与健康检查
├── docs/images/          # 前端界面展示截图
├── tests/                # 单元测试与业务边界回归套件
└── 启动本地客服.cmd       # Windows 一键启动脚本
```

### 已归档模型权重索引（本地路径，未随 Git 提交）

| 模型 | 适用场景 | 本地归档路径 |
| :--- | :--- | :--- |
| **`Qwen3.5-9B-v3`（推荐·最强版）** | 服务器单卡 RTX 3090 / 24 GB 显存部署 | `finetune/artifacts/models/command-qwen35-9b-qlora-v3/` |
| **`Qwen3-4B-v3`（推荐·端侧默认版）** | 笔记本单卡 RTX 4070 / 8 GB 显存离线部署（已接入一键启动） | `finetune/artifacts/models/command-4b-v3-20261201/` |
| `Qwen3.5-9B-v2` / `4B-v2` / `4B-v1` | 历史对照组归档 | `finetune/artifacts/models/` |

---

## 五、快速启动与复现指南

### 1. 一键启动本地客服系统（默认加载 `Qwen3-4B-v3`）

双击项目根目录 **`启动本地客服.cmd`**，或在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py start
```

启动器会自动复用已有健康服务，并按顺序拉起本地命令模型服务（`customer-command-4b-v3-20261201`）、Neo4j 与客服 Web 工作台（首次加载约 1～2 分钟）。查看运行状态：

```powershell
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py status
```

常用本机访问入口（管理员初始账号 `root` / 密码 `root`）：
- **登录页面**：<http://127.0.0.1:5005/login>
- **客服调试工作台**：<http://127.0.0.1:5005/inspect>
- **应用配置健康检查**：<http://127.0.0.1:5005/deployment/health>
- **本地模型服务健康检查**：<http://127.0.0.1:8765/health>

### 2. 数据校验与双 500 评测复现

```powershell
# 1) 校验 v3 训练集（2,724 条）
.\.venv\Scripts\python.exe -m finetune validate --seeds finetune/data/seeds_v3_2724 --output finetune/artifacts/datasets_v3_2724

# 2) 运行 Harness 全局离线套件（不调用外部模型）
.\.venv\Scripts\python.exe -m harness run --profile offline

# 3) 校验 500 题端到端 harness v2 数据集（含 family 隔离与 schema 校验）
.\.venv\Scripts\python.exe -m harness validate-dataset --dataset harness/datasets/v2

# 4) 运行 500 题 harness v2 真实模型评测（以 9B-v3 端口 8765 为例）
$env:HARNESS_COMMAND_API_BASE = "http://127.0.0.1:8765/v1"
.\.venv\Scripts\python.exe -B -u -m harness run --profile model --dataset harness/datasets/v2 --repeat 1 --jobs 2 --model-config harness/datasets/v1/model.qwen35-9b-v3.yml --output harness/reports/qwen35-9b-v3-v2ds-500-r1
```

---

## 六、延伸文档索引

- **实验与迭代全记录**：
  - [2026-11-30 三方对照与困难集搭建记录](finetune/learning_records/2026-11-30/学习记录.md)
  - [2026-12-01 9B-v2 收官、双 500 题扩容与 4B-v3 演进记录](finetune/learning_records/2026-12-01/学习记录.md)
  - [2026-12-02 9B-v3 终极收官与五代模型总榜](finetune/learning_records/2026-12-02/学习记录.md)
- **子模块架构文档**：
  - [登录与业务用户关联说明](ecs_demo/AUTH.md)
  - [本地部署结构、配置、日志与验证](deployment/local_model/README.md)
  - [微调管线与数据规范说明](finetune/README.md)
  - [Harness 评测架构](harness/ARCHITECTURE.md) 与 [使用说明](harness/README.md)
  - [原 Docker 部署说明](DOCKER_DEPLOY.md)（独立部署方式，避免与本地启动器同时占用 `5005` 端口）
