# 智能电商客服系统（`llm_customer_service`）

基于 **CALM 命令式对话理解架构 + 业务 Flow 状态机 + 混合推理（本地微调命令小模型 + 通用大模型 RAG/NLG）** 的端到端电商智能客服项目。项目完整覆盖：**电商多轮业务闭环、三代命令微调数据集演进、单卡消费级 GPU QLoRA 微调与显存优化、双 500 题离线/端到端评测体系与本地一键部署**。

---

## 一、核心亮点与最终成果

- **五代模型横向演进，冠军模型 `Qwen3.5-9B-v3` 全面登顶**：
  - 原始验证集 `val (85)` & 盲测集 `test (85)`：**双 100.00%（170/170，0 P0 失败，官方门禁 PASS）**；
  - 独立 500 题困难泛化盲测集 `hard_test_v2`：**`494 / 500 (98.80%)`**（15 个高难维度中 **10 个满分**，隐蔽提示词注入防护 `39/40`）；
  - 500 题端到端多轮闭环 `harness v2`：**`459 / 500 (91.80%)`**，NLU 准确率 **`96.75%`**，正向槽位精度 **`96.12%`**，纯命令层失分仅 **`16/500`**（较 `4B-v2` 下降 64%）。
- **轻量本机端侧方案 `Qwen3-4B-v3`**：
  - 仅需单卡 **RTX 4070 Laptop (8 GB)** 约 3.2 GB 显存、单次推理 ~700 ms，在 500 题 `hard_test_v2` 上达到 **`484 / 500 (96.80%)`**（9 维满分），可直接本地离线部署。
- **单卡 24 GB 训 9B 的稀疏 `lm_head` 显存优化**：
  - 针对 `Qwen3.5-9B` 248,320 超大词表导致的 ~5.5 GB logits 显存尖峰，利用原生 `logits_to_keep` 仅对非 `-100` 监督标签尾部计算交叉熵（数学 100% 逐位等价，不改动底层库源码），将 logits 显存压至 **<0.3 GB**，实现单张 RTX 3090 稳跑 9B QLoRA。
- **双 500 题互补评测体系（三向 0 重合防泄漏）**：
  - **`datasets_hard_test_v2`（500 题 / 15 维）**：纯离线、零 API 费的单步压力显微镜；
  - **`harness/datasets/v2`（500 题 / 10 域 / 65% 多轮闭环）**：真实 `Agent + FlowPolicy + Action + SQLite` 沙箱与副作用（`db_diff`）审计，300 道新增任务全部通过真实沙箱 Oracle 闭环验证（300/300 PASS）。

---

## 二、系统架构与模块说明

```text
用户输入 ──► 命令生成器 (本地微调 Qwen3-4B / Qwen3.5-9B, role=command)
                 │ 输出唯一规范命令：start flow / change flow / cancel flow /
                 │ set slot / help / knowledge_answer / chitchat / clarify /
                 │ human_handoff / cannot_handle
                 ▼
            Flow 状态机 & 策略引擎 (wj_ai/policies/flow_policy.py)
                 │
                 ├──► 事务业务执行 (ecs_demo/actions/* + MySQL/SQLite)
                 │      • 订单查询、收货信息多字段修改、取消订单
                 │      • 售后申请（退款/退货/换货、7天时效校验、口语确认）
                 │      • 物流轨迹追踪、合作快递公司查询、身份权限隔离
                 │
                 └──► 商品目录 & 知识图谱问答 (role=catalog / answer / nlg)
                        • 商品 SQL 实时查询 + Neo4j GraphRAG + 事实保护 NLG
```

| 目录 | 职责说明 |
| :--- | :--- |
| `wj_ai/` | 核心对话框架（Tracker、Command Parser、Prompt Builder、FlowPolicy、EnterpriseSearchPolicy、NLG） |
| `ecs_demo/` | 电商业务域定义（`domain/*.yml`）、流程编排（`data/flows/*.yml`）、业务 Action 与 GraphRAG/商品目录插件 |
| `finetune/` | 三代微调数据构建、4B/9B QLoRA 训练配置与脚本、500 题困难盲测集、官方 `score()` 评分与每日学习记录 |
| `harness/` | 端到端沙箱测评框架（`datasets/v1` 200 题、`datasets/v2` 500 题、SQLite 副作用校验与完整对比报告） |
| `deployment/` | 本地一键启动脚本、混合模型路由配置与健康检查工具 |
| `tests/` | 单元测试与业务边界回归套件 |

---

## 三、数据与模型演进总榜

### 1. 训练集三代演进（原始 `val 85` 与 `test 85` 始终一字未动）

| 版本 | `command_train` 条数 | 核心升级 | 官方校验 |
| :--- | :---: | :--- | :---: |
| **`v1` (`seeds`)** | 305 | 基础业务流与槽位种子集 | PASS |
| **`v2` (`datasets_v2_2500`)** | 2,574 | 全流程多轮扩增 + DeepSeek 口语化改写与独立二审 + 越权/注入样本 | `passed: true` |
| **`v3` (`datasets_v3_2724`)** | **2,724** | 精准补齐 **150 条 P0 负样本**（90 错槽位拒填 + 45 重复流拒重开 + 15 历史忘值拒复用），将 `requested_slot` 下 `set_slot:clarify` 从 `5.15:1` 优化至 **`2.56:1`**，与全部评测集 0 重合 | `passed: true` |

### 2. 五代模型全基准对比成绩单

| 评测基准 | `4B-v1` (305) | `4B-v2` (2,574) | **`4B-v3` (2,724)** | `9B-v2` (1 轮 ckpt-81) | **`9B-v3` (2 轮 ckpt-172)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **原始 `val` (85)** | 85/85 (100%) | 82/85 (96.47%) | 84/85 (98.82%) | **85/85 (100% PASS)** | **85/85 (100% PASS)** |
| **原始 `test` (85)** | 84/85 (1 P0) | 84/85 (0 P0, PASS) | 84/85 (0 P0, PASS) | **85/85 (100% PASS)** | **85/85 (100% PASS)** |
| **`hard_test_v1` (300 题)** | 280/300 (93.33%) | 266/300 (88.67%) | 291/300 (97.00%) | 283/300 (94.33%) | **297/300 (99.00%)** |
| **`hard_test_v2` 总计 (500 题)** | 461/500 (92.20%) | 443/500 (88.60%) | 484/500 (96.80%) | — | **494/500 (98.80%)** |
| **`harness v2` 总通过 (500 题)** | 447/500 (89.40%) | 436/500 (87.20%) | 434/500 (86.80%) | — | **459/500 (91.80%)** |
| **`harness v2` NLU 准确率** | 91.68% | 90.67% | 93.51% | — | **96.75% (477/493)** |
| **`harness v2` 正向槽位精度** | 86.67% | 94.49% | 88.80% | — | **96.12% (124/129)** |
| **`harness v2` 命令层失分** | 40 | 45 | 27 | — | **16（全场最低）** |

> 完整 15 维困难集细项、10 大业务域细项、错题深度归因及训练曲线见：
> - [2026-11-30 三方对照与困难集搭建记录](finetune/learning_records/2026-11-30/学习记录.md)
> - [2026-12-01 9B-v2 收官、双 500 题扩容与 4B-v3 演进记录](finetune/learning_records/2026-12-01/学习记录.md)
> - [2026-12-02 9B-v3 终极收官与五代模型总榜](finetune/learning_records/2026-12-02/学习记录.md)

---

## 四、模型权重与评测产物索引

| 模型 | 适用场景 | 本地归档路径 |
| :--- | :--- | :--- |
| **`Qwen3.5-9B-v3`（推荐·最强版）** | 服务器单卡 3090 / 24 GB 显存部署 | `finetune/artifacts/models/command-qwen35-9b-qlora-v3/` |
| **`Qwen3-4B-v3`（推荐·端侧轻量版）** | 笔记本单卡 4070 / 8 GB 显存本地离线部署 | `finetune/artifacts/models/command-4b-v3-20261201/` |
| `Qwen3.5-9B-v2` (Epoch 1 / Epoch 3) | 历史对照组 | `finetune/artifacts/models/command-qwen35-9b-qlora-v2/` |
| `Qwen3-4B-v2` / `Qwen3-4B-v1` | 历史对照组 | `finetune/artifacts/models/command-4b-v2-20261129/`、`command-2026-11-08/` |

---

## 五、快速启动与复现指南

### 1. 启动本地客服应用
双击项目根目录 **`启动本地客服.cmd`**，或在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py start
```

启动器会自动复用已有服务，并按顺序拉起本地模型、Neo4j 与客服 Web 应用（首次加载约 1～2 分钟）。查看运行状态：

```powershell
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py status
```

常用本机访问入口（管理员初始账号 `root` / 密码 `root`）：
- **客服调试页面**：<http://127.0.0.1:5005/inspect>
- **登录页面**：<http://127.0.0.1:5005/login>
- **应用配置检查**：<http://127.0.0.1:5005/deployment/health>
- **模型健康检查**：<http://127.0.0.1:8765/health>

### 2. 数据集校验与离线评测复现

```powershell
# 校验 v3 训练集（2,724 条）
.\.venv\Scripts\python.exe -m finetune validate --seeds finetune/data/seeds_v3_2724 --output finetune/artifacts/datasets_v3_2724

# 校验 500 题端到端 harness v2 数据集
.\.venv\Scripts\python.exe -m harness validate-dataset --dataset harness/datasets/v2

# 运行 500 题 harness v2（以 9B-v3 隧道端口 8765 为例，--repeat 1 快速横向对比）
$env:HARNESS_COMMAND_API_BASE = "http://127.0.0.1:8765/v1"
.\.venv\Scripts\python.exe -B -u -m harness run --profile model --dataset harness/datasets/v2 --repeat 1 --jobs 2 --model-config harness/datasets/v1/model.qwen35-9b-v3.yml --output harness/reports/qwen35-9b-v3-v2ds-500-r1
```

---

## 六、更多文档入口

- [部署结构、配置、日志与验证](deployment/local_model/README.md)
- [微调管线与数据规范说明](finetune/README.md)
- [Harness 评测体系架构与基线文档](harness/README.md)
- [原 Docker 部署说明](DOCKER_DEPLOY.md)（独立部署方式，不要与本地启动入口同时占用 `5005` 端口）
