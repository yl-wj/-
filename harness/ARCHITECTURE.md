# 全项目 Harness 架构

## 被测项目的执行链

```mermaid
flowchart TD
  U[浏览器 / REST / WebSocket / CLI] --> A[AuthService 与服务端身份绑定]
  A --> API[WJServer / 输入通道]
  API --> AG[Agent.handle_message]
  AG --> TS[TrackerStore / DialogueStateTracker]
  AG --> UN[understand: PromptBuilder → LLM → CommandParser → CommandProcessor]
  UN --> PO[policy: FlowPolicy / EnterpriseSearchPolicy]
  PO --> AC[action: 固定回复 / 订单 / 物流 / 售后]
  AC --> GU[guard: 动作次数保护]
  GU --> PO
  GU --> RE[response / 结构化回复 / 历史保存]
  AC --> NL[ResponseRephraser]
  NL --> RE
  PO --> RR[GraphRAG]
  RR --> PC[ProductCatalog → sku_info]
  RR --> N4[Cypher 校验与 Neo4j]
  AC --> DB[业务数据库与事务]
  RE --> U
  TR[Trainer / 模型归档 / CLI] --> AG
```

重点是端到端因果链：例如“修改收货地址”应当经过正确 Flow、收集必需槽位、确认、检查订单归属、提交事务，再返回与提交结果一致的回复。某一层单测通过，不能替代整条任务的验收。

当前 `Agent.load` 可能加载 `models/` 中的归档配置；源码、归档、Flow、提示词必须分别记录版本。离线套件以源码和各自 fixture 为目标，不承诺覆盖当前部署归档。交付套件在临时工程验证打包和还原。

## Harness 的总体结构

```mermaid
flowchart LR
  C[套件清单 / 版本化任务 / 数据 fixture] --> R[Runner: 选择范围、重复、预算、超时]
  R --> W[独立工作进程 / 每例隔离]
  W --> SUT[真实项目实现]
  F[脚本模型 / 沙箱数据库 / 故障注入] --> SUT
  SUT --> E[轨迹与业务证据]
  E --> G[确定性断言 / 数据库终态 oracle]
  E -.后续.-> J[辅助 LLM Judge / 人工抽检]
  G --> Q[分业务域指标与硬门禁]
  J -.辅助评分.-> Q
  Q --> O[JSON / Markdown / 基线比较 / CI]
```

职责分成六部分：

| 部分 | 责任 | 本次状态 |
|---|---|---|
| 套件与任务 | 业务范围、输入、前置状态、允许副作用、验收条件 | `suites.yml` 与 `datasets/v1/` 200 任务可执行；80/120 家族隔离 |
| 环境 | LLM、数据库、会话、时钟、故障、账户隔离 | 离线测试按例构建 SQLite/内存/临时目录；真服务待建 |
| 执行器 | 驱动真实组件、业务流程和接口，控制超时与重复 | Python/Node 与真实模型独立工作进程已接入；浏览器待建 |
| 观察器 | 记录命令、流程、槽位、动作、调用、数据变化与回复 | model 统一阶段轨迹、原始输出/usage 和每轮快照已实现 |
| 评分器 | 独立验证业务结果、事实、身份边界与任务完成 | `graders/` 校验标注、原始 SQLite 表快照及写入白名单；真库 oracle 待 C 阶段 |
| 报告和门禁 | 分域结果、重复稳定性、回归定位和环境指纹 | 已实现离线报告、逐项比较和失败退出码 |

不把已有测试重写成另一套同义测试。离线阶段接入已验证的用例；模型和真库阶段复用这些业务预期，但替换边界适配器。

## 五类运行环境

| 环境 | 模型 | 数据与入口 | 能回答的问题 |
|---|---|---|---|
| offline（已实现） | 脚本或 mock | 真业务代码 + 隔离 SQLite/内存/进程内 API | 命令正确时执行链是否正确，边界是否守住 |
| model（已实现） | 真实配置模型，禁用缓存并固定参数重复执行 | 真提示词 + 每例重建 SQLite + 多轮 Agent/进程内 HTTP | 自然语言能否被正确理解并完成任务；标签审核状态另列 |
| integration（规划） | 先脚本，后真实模型 | 专用 MySQL/Redis/Neo4j + 实际配置与业务 Flow | SQL 方言、事务、缓存、重连、持久化是否正确 |
| e2e（规划） | 脚本基线 + 少量真实模型 | 独立服务 + 真实浏览器 + HTTP/WS | 用户从登录到点击按钮、收到结果的路径是否正常 |
| performance（规划） | 脚本和真实模型分别统计 | 独立部署与受控数据 | 延迟、吞吐、成本、并发隔离和退化边界 |

`smoke` 是 offline 的较小子集，不是第六种能力评测。真库写操作必须落到专用测评数据实例；每例重置/事务回滚。只读检索账户和需要写订单/售后的账户分别配置。默认不连接现有业务库。

## 一个任务如何执行与判定

以“修改地址，先取消确认，再重新确认”为例：

1. 创建 A、B 两个账户和各自的订单、地址；保存修改前数据库快照。
2. 通过指定入口发送用户话术/按钮 payload；每个步骤执行真实消息处理图。
3. 记录本轮生成的命令、实际执行的动作、收集槽位、流程栈以及回复。
4. 取消确认后验证订单地址没有变化，也没有多余地址记录或成功承诺。
5. 再次确认后验证仅 A 的目标订单引用正确地址，B 的数据完全不变。
6. 重新加载会话，验证 API 历史、按钮和最终回复与实际保存结果一致。
7. 任一步发生越权写入、提前提交或虚构成功，整个任务判为失败；不能被语言流畅度分数抵消。

商品完整列表同理：先从独立 fixture 得到期望 SKU 集，再比较查询结果及最终展示项的缺失、额外、重复、价格与库存。检索到一条非空结果不等于任务完成。

## 统一任务协议与轨迹（B 阶段实现）

`tasks.py` 定义任务的 `id / domain / family / split / priority / annotation / inputs / checkpoints / allowed_side_effects`。`inputs` 包含 `fixture_version / fixture / identity / initial_state / turns / budgets / mode / transport / nlg`。工作进程只接收 inputs，评分预期不传入模型适配器。可执行任务在 `datasets/v1/tasks.jsonl`；`scenarios/project_acceptance.yml` 仍是早期规格示例，不重复计数。

统一观察器保存以下证据（字段组织见 `trace.py` 与每次尝试的 JSON）：

```text
run_id / case_id / attempt / turn_id / trace_id / target_version
identity_reference                # 合成用户编号，不保存 Cookie 或密码
input / channel / button_payload
raw_command_output / parsed_commands / parse_errors
flow_before_after / slot_diff / actual_actions
tool_calls / parameters_redacted / returned_evidence / backend
transaction_outcome / business_db_diff
response_text / structured_payload / nlg_changed_fields
stage_latency / model_usage / retry_count / failure_reason
```

观察器应当包装现有组件接口；不能为了记录额外调用 `tracker.to_dict()`，因为该方法会保存当前轮次。记录命令应直接包裹 `LLMCommandGenerator.generate` 和 `CommandProcessor.process`，避免误从历史最后一轮推断命令。

`get_action`、业务 SessionLocal、LLMClient、TrackerStore、Retriever 都是适配边界。测试替换边界，不把完整 Agent 响应直接写死。SQL/Cypher 与数据库 diff 只对合成数据记录；凭据和真实用户内容不进入产物。

## 独立评分和硬门禁

- 路由：对比真实解析命令与标注；关键意图单独计算召回。
- 槽位：规范值、提取来源、非法编号、布尔否定和当前收集目标；同时检查未要求的槽位没有被污染。
- 流程：分支、暂停/恢复、取消、重复确认和状态终点。
- 动作：事务结果、记录数量和字段差异、提交时资格复核、归属和幂等。
- 会话：跨用户隔离、重载后的身份和收集步骤、历史与实际发送内容一致。
- 回复：受支持能力、检索事实、金额/订单号/库存/列表完整性和结构化按钮不变。
- 故障：模型/数据库/NLG 失败时没有越权副作用、无限循环或虚构成功。
- 接口与交付：鉴权、HTTP/WS 协议、实际页面交互、配置校验、归档和运行版本一致。

上述条件以代码断言、独立查询和人工确认的业务规则为准。LLM Judge 只辅助评价措辞与解释充分性，不能独自判定数据库写入成功、合法权限或金额正确。

offline 硬门禁要求所有所选套件全部通过。model 要求所有所选尝试和规定重复全部通过，另以 `release_ready` 要求标签人工审核。缺失证据、未触发的故障注入、预算耗尽、源文件/数据漂移、空跑、超时和边界连接违规均不报成功。按领域展示结果，不用一个平均数掩盖订单或权限失败。详细实现见 [PHASE_B.md](PHASE_B.md)。
