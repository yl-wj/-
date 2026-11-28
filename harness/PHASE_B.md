# 阶段 B：任务数据与真实模型

本阶段实现自然语言任务到真实命令生成和多轮业务执行的评测链。默认读取源码中的 Domain、Flow、提示词和 Action，运行 `Agent.handle_message`；`command` 模式只执行真实生成器、解析器和处理器，用于单层定位。不会用预先写好的 Agent 回复替代业务执行。

## 官方文档如何落实

采用 OpenAI 官方文档中的评测原则，在本地实现，不依赖托管 Evals 服务：

| 官方来源 | 本项目的实现 |
|---|---|
| [Harness-aware evaluation of plugins](https://developers.openai.com/cookbook/examples/partners/harness_aware_plugin_evals/harness_aware_plugin_evals) | 将组件契约、命令层和完整 Agent 任务分开；真实提示词、上下文和业务工具保持一致；各层保留可比较的证据 |
| [Trace grading](https://developers.openai.com/api/docs/guides/trace-grading) | 记录生成、解析/处理、策略、动作、SQL、事务、会话持久化、检索、NLG；输出结构化断言和最早失败层 |
| [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 固定任务、典型/边界/故障/对抗覆盖、开发与保留家族隔离、重复尝试、人工校准标签，以及同范围回归比较 |

## 文件与边界

| 文件 | 责任 |
|---|---|
| `tasks.py` | 严格任务协议、标签状态、配额和家族隔离校验 |
| `datasets/v1/tasks.jsonl` | 200 个独立任务及每轮检查点；80 dev / 120 holdout |
| `datasets/v1/fixture.json` | 固定合成用户、订单、地址、商品、知识事实和时间 |
| `adapters/llm.py` | `create_llm_client`、禁用缓存、用量/成本、预算和凭据脱敏 |
| `adapters/agent.py` | 真实生成器/处理器/Agent、HTTP AuthService、JSON 重载和并发用户会话 |
| `adapters/sandbox.py` | 每次重建 SQLite、真实业务 Action 和商品目录查询、固定合成图证据 |
| `trace.py` | 被动观察，避免观察器调用会提交轮次的 `tracker.to_dict()` |
| `workers/model_worker.py` | 独立工作进程，硬超时和中断前轨迹保存 |
| `graders/checkpoints.py` | 独立核对命令、槽位、流程、数据库、金额、集合、权限和回复 |
| `model_runner.py` | 全部尝试、分域指标、稳定性、报告与回归比较 |
| `checks/test_model_harness.py` | 评分器和执行器自身的防假通过回归；不调用付费模型 |

运行器持有完整 Task；工作进程只接收 TaskInput。后者没有 task ID、预期、检查点、评分器、优先级或标签说明，包含正常业务初始状态、输入、fixture 和预算。真实模型只能收到业务 Prompt、用户历史和工具事实。故障注入由环境适配器实施，不能作为模型正确率样本。

SQLite 每次从合成 fixture 重建，Action 自己 commit 后也不会污染下一次。业务表原始查询构成 oracle，不调用被测过滤器来计算答案。每轮独立比较所有业务表，写入白名单同时约束表、记录归属、字段、操作和允许轮次；确认之前的写入即使最终结果正确也会失败。

商品任务使用真实 ProductCatalog 的规划模型、参数化 SQL 和列表格式化。图任务使用注明 `synthetic.graph` 的固定实体/关系证据；这检验模型选路、答案事实和用户范围，**不表示已验证 Neo4j、嵌入召回或真实图检索相关性**。这些属于 C 阶段。

## 配置与执行

在项目根目录执行：

```powershell
& '.venv/Scripts/python.exe' -m harness validate-dataset
& '.venv/Scripts/python.exe' -m harness list --profile model
& '.venv/Scripts/python.exe' -m harness run --profile model --jobs 4 --output harness/reports/model-full
```

默认 `datasets/v1/model.yml` 使用项目当前配置的 `qwen-plus`、温度 0、最多 512 输出 Token、30 秒调用超时；不会自动升级模型。`DASHSCOPE_API_KEY` 必须已经在进程环境中。也可传 `--model-config harness/my-model.local.yml`；`.local.yml` 不进入版本控制。配置文件只保存凭据/端点的环境变量名。

如需**命令生成使用本地模型、其余角色（`catalog`/`answer`/`nlg`）使用 API**：

```powershell
$env:DASHSCOPE_API_KEY = '<API Key>'
$env:HARNESS_COMMAND_API_BASE = 'http://127.0.0.1:8765/v1'
& '.venv/Scripts/python.exe' -m harness run --profile model --model-config harness/datasets/v1/model.local-command.yml --jobs 2
```

模型配置中的 `roles.<role>` 可分别覆写 `command`、`catalog`、`answer`、`nlg` 的模型、超时、参数与单价；也可通过 `HARNESS_COMMAND_LLM_PROVIDER`、`HARNESS_COMMAND_LLM_MODEL`、`HARNESS_COMMAND_API_BASE_ENV`、`HARNESS_COMMAND_API_KEY_ENV` 在运行时覆写命令生成模型。

例如使用 OpenAI：

```powershell
$env:HARNESS_LLM_PROVIDER = 'openai'
$env:HARNESS_LLM_MODEL = '<明确指定的模型名>'
$env:HARNESS_API_KEY_ENV = 'OPENAI_API_KEY'
# OPENAI_API_KEY 由自己的环境或凭据管理器提供
& '.venv/Scripts/python.exe' -m harness run --profile model --split dev
```

兼容服务可令 `HARNESS_API_BASE_ENV=MY_MODEL_API_BASE`，将实际 URL 放在 `MY_MODEL_API_BASE` 中。Azure 端点的变量名和 API 版本通过配置文件指定。报告仅保存端点哈希、模型与非敏感参数；凭据、Cookie、密码、Bearer 内容、URL 认证和查询参数会脱敏。

普通任务默认 3 次、P0 默认 5 次，v1 全集共 806 次尝试。`--repeat 1` 仅作诊断，`repetitions_sufficient=false`、重复门禁失败。每次均重新请求模型，关闭客户端响应缓存。`--task`、`--domain`、`--split`、`--limit` 都记录在所选任务范围内，不能将局部报告称为全量结果。

任务默认最多 12 轮、30 次模型调用、120 秒；超过上限计失败。父进程另加 15 秒启动/清理宽限，硬终止卡住的工作进程并保留已有轨迹。API、解析、存储异常即使被产品回退吞掉，仍可通过观察证据发现。

`--max-run-tokens N` 和 `--max-run-cost N` 控制整个运行；使用全局预算时必须 `--jobs 1`。金额预算必须显式配置输入/输出每百万 Token 的价格，单位由配置者统一。一次在途请求可能跨过上限，跨限结果和后续未执行任务均计失败，不删除样本。提供商未返回所需用量、请求中断且消费未知时，保留 null；有全局消费上限时停止后续调用。未配置价格的成本不是 0，而是未知。

并行功能评测可用 `--jobs 2`～`16`，不同尝试有独立进程与数据。它只加快功能评测，不作为 E 阶段负载测试。应用层调用次数可统计；供应商 SDK 未暴露的内部重试次数保留未知。

## 产物与门禁

```text
reports/<run>/
  report.json          # 版本指纹、全部尝试、所有断言、分域指标
  summary.md           # 人可读的结果与失败定位
  attempts.jsonl       # 按完成顺序落盘，支持中断后审计
  attempts/<id>-<n>.json
                       # 运行输入、原始输出/usage、完整阶段轨迹、每轮前后快照
```

报告分别提供命令层/多轮任务通过率、主归属统计、关键意图召回、槽位准确率、每次均通过的任务比例、P0 失败数、首个失败层、未执行任务和缺失用量。注入的命令输出不进入真实 NLU 指标。空集、缺失证据、未执行轮次、工作进程退出/超时和预算耗尽不会报通过。配置的故障也必须在相应轮次实际触发，否则判为未覆盖失败。

`gate_passed` 要求所选全部尝试通过且重复次数足够；`release_ready` 还要求所选标签全部经过具名人工审核。运行中代码或数据变动也使门禁失败，不能将混合版本报告提升为基线。模型本身或现有业务缺陷造成的失败会原样保留，B 阶段不通过放宽预期修复结果。

同范围比较：

```powershell
& '.venv/Scripts/python.exe' -m harness compare harness/reports/before/report.json harness/reports/after/report.json
```

任务集哈希、任务选择、重复次数、数据库模式或并行度不同会拒绝比较；有源文件/数据漂移的报告也拒绝比较。相同范围按稳定 checkpoint ID 检测回归，不以平均通过率相同掩盖单例退化。

标签复核后可对原始测量重评分，避免为评分规则变化重复付费调用模型：

```powershell
& '.venv/Scripts/python.exe' -m harness regrade `
  --source-report harness/reports/original/report.json `
  --source-report harness/reports/changed-input-rerun/report.json `
  --output harness/reports/regraded
```

`regrade` 核对每次完整运行输入、执行组件/提示词/业务代码/fixture 哈希、依赖版本、模型参数和并行度。只有标签或评分规则变化时才能直接沿用测量；修改用户输入的任务必须完整重跑其全部重复。相同任务/重复若存在两份匹配测量会拒绝执行，不按通过与否选结果；同一 trace ID 不能冒充不同重复。旧评分结论不被信任，所有断言重新计算。产物保存原始测量路径、来源哈希和被替换输入的排除原因，`new_model_calls=0`，并建立新数据基线。执行组件发生变化时必须重新测量，不能用重评分替代模型/提示词变更评测。

当前数据为根据仓库契约编写的标签，`review_status=pending`。必须由业务人员确认预期，尤其是歧义话术、七天边界和故障恢复语义，再改为具名人工审核状态。实现可执行与业务标签获批是两项独立验收。

本机交付实测：离线 **226/226**；最终数据对应 **806 次独立尝试，761 次通过，189/200 个任务每次都通过**，门禁 FAIL。全部测量和标注校正经过输入/执行指纹核验后重评分；这不是额外生成的 806 次调用。失败与标签审核状态见 [PHASE_B_BASELINE.md](PHASE_B_BASELINE.md)。
