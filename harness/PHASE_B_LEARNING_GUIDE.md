# B 阶段实际架构、学习路线与后续设计

依据：2026-11-11 的当前源码、[B 阶段说明](PHASE_B.md)、[交付实测](PHASE_B_BASELINE.md)和本机已有测量轨迹。本文中的统计是该次交付记录；本次整理重新校验了任务集，没有重新发起模型测量。

建议按这个顺序学习：**跟通一条客服业务 → 看懂一个真实失败 → 理解评测系统如何证明结果 → 设计真服务、浏览器和性能验证。** 每天 60～90 分钟，约两周完成下面的 10 次学习。

## 1. 现在实际交付到了哪里

| 对象 | 已实现的能力 | 当前结论 |
|---|---|---|
| A：离线回归 | 登记已有测试、隔离执行、报告、逐项回归比较 | 交付记录为 17 套件、226/226 通过；其中 43 项检查模型评测器自身 |
| B：真实模型评测 | 固定任务、真实命令/Agent 执行、逐轮证据、独立评分、重复测量与版本校验 | 200 任务、806 次尝试；761 次通过；189 个任务每次都通过 |
| B：业务验收 | 草案标签、P0 结果、人工审核状态分别报告 | 11 个任务存在失败、45 次失败尝试，其中 P0 失败尝试 30 次；200 条标签全部待审核 |
| C～E | 真数据库集成、独立服务和真实浏览器、性能与持续门禁 | 仍待实现 |

`gate_passed=false`，`release_ready=false`。B 的可执行实现已经交付，模型和业务验收仍有未满足项。当前门禁要求所选尝试全部通过、重复足够；发布就绪还要求所选标签经过具名人工审核。

还要分清两个模型配置：本次 B 基线使用 [model.yml](datasets/v1/model.yml) 中的 `qwen-plus`；[本地部署入口](../deployment/local_model/app.py)使用独立的本地命令模型配置。**这次 B 结果不能直接当作本地 Qwen3-4B 命令模型的评测结果。**

## 2. 两套相互配合的实际架构

![B 阶段实际架构](diagrams/phase-b-architecture.png)

[打开可缩放架构图](diagrams/phase-b-architecture.svg)

### 客服执行链：理解请求、执行业务、返回结果

```mermaid
flowchart TD
    U[用户文本或按钮] --> API[Web API：AuthService / WJServer]
    API --> A[Agent.handle_message]
    A <--> T[TrackerStore / Tracker：身份、槽位、历史、流程栈]
    A --> I{understand：输入类型}
    I -->|自然语言| L[PromptBuilder → LLMCommandGenerator → CommandParser]
    I -->|按钮 payload| B[解析结构化槽位命令]
    L --> P[CommandProcessor：执行命令、更新 Tracker]
    B --> P
    P --> S[policy：PolicyEnsemble]
    S --> F[FlowPolicy / FlowExecutor]
    S --> K[EnterpriseSearchPolicy：检索与知识回答]
    F --> D{条件路由}
    K --> D
    D -->|有待执行动作| X[action：订单 / 物流 / 售后 / 模板回复]
    X --> N[可选 NLG、汇集回复、记录机器人历史]
    N --> G[guard：限制本轮动作数]
    G -->|继续| S
    G -->|结束| R[response：结束消息处理图]
    D -->|action_listen / 已结束| R
    R --> V[Agent 安排异步保存 Tracker、构造返回结果]
    V --> API
```

这里的核心对象是 `Tracker`。它保存当前用户、已收集槽位、流程栈和对话历史。LLM 生成命令，`CommandProcessor` 更新状态，策略选择动作，Action 负责实际业务操作。一次用户输入可能触发多个动作；等待收集下一个槽位时，当前轮结束，下一条输入继续使用原来的流程状态。

`guard` 主要限制动作次数。身份和订单归属还需要服务端身份绑定、命令约束和业务 Action 检查共同保证。Agent 返回结果时安排后台保存；B 适配器还会等待保存任务，核对是否真正落盘。

### B 阶段评测链：输入、执行证据、独立判定

```mermaid
flowchart LR
    DS[Task / tasks.jsonl：输入、预期、允许副作用] --> RUN[model_runner：选择任务、重复、超时、预算]
    RUN -->|仅 TaskInput、配置、fixture 路径| W[独立 model_worker]
    W --> AD[AgentAdapter]
    AD --> C[command 模式：真实生成器 → 解析器 → 处理器]
    AD --> D[dialogue 模式：真实 Agent / 进程内 HTTP]
    ENV[每次重建 SQLite、临时 JSON 会话、固定时钟、故障注入] --> AD
    LLM[ObservedLLM → create_llm_client → 真实 qwen-plus] --> C
    LLM --> D
    C --> TR[Trace：原始输出、命令、流程、动作、SQL、usage、逐轮快照]
    D --> TR
    TR --> GR[父进程 grade：独立检查点和业务数据核对]
    DS -->|checkpoints / allowed_side_effects| GR
    GR --> OUT[报告、分域指标、重复稳定性、门禁]
```

两种执行模式的定位不同：`command` 只测真实生成器、解析器和处理器，便于定位理解层；`dialogue` 才走完整 Agent 和业务流程。200 个任务中，两者分别是 66 和 134 个。

当前 B 环境的几个关键事实：

- 真实执行源码里的 Domain、Flow、Prompt 和 Action；通过适配器替换数据库、会话和检索边界。
- 每次尝试重建合成 SQLite 数据和临时 JSON 会话；时间固定为合成 fixture 的业务时间。
- HTTP 任务调用真实 AuthService 和 WJServer，但入口是进程内 ASGI，并未启动真实浏览器。
- 商品任务使用真实 ProductCatalog 规划、参数化 SQL 和格式化；图任务使用固定合成图证据。Neo4j、向量召回和真实图相关性留待 C 阶段验证。
- 原始 Prompt、输出、命令、动作、用量和数据快照进入轨迹。检查点和标签留在评分侧，模型不能读取标准答案。

## 3. 先认识这 7 个概念

| 名称 | 在这里具体指什么 |
|---|---|
| Harness | 包住真实应用的运行、观察、评分和报告系统 |
| Task | 一道完整任务：输入、场景归属、预期、优先级、审核状态和允许副作用 |
| TaskInput | 可以交给执行器的正常业务上下文；不含任务 ID、标签和评分规则 |
| Fixture | 可重复建立的合成用户、订单、商品、知识和时间 |
| Trace | 某次尝试实际发生的事件和状态证据 |
| Checkpoint / oracle | 检查点定义要验证什么；独立期望和原始数据库查询提供判定依据 |
| Gate | 根据全部断言、执行完整性和重复要求作出通过/失败判断 |

最重要的关系是：**Task 定义怎样才算完成，Trace 记录实际发生什么，Grader 比较二者。**

## 4. 用一个真实失败把代码串起来

先看 [slots_017 的原始尝试](reports/phase-b-reviewed-baseline/attempts/slots_017-1.json)。这是已经公开在交付记录中的保留集失败，适合阅读根因；日常调参仍使用 dev，保留集用于冻结版本验收。

任务处于 `modify_order_receive_info` 流程，正在收集 `receiver_phone`，用户输入 `13900000088`。

```text
用户输入                 13900000088
模型原始输出             set slot receiver_phone "13900000088"
解析后命令               value = 13900000088       # 整数
独立预期                 value = "13900000088"     # 字符串
首个失败                 第 1 轮 / command_slots / check_01
```

模型原始输出保留了引号，但 [clean_extracted_value](../wj_ai/dialogue_understanding/commands/slot_commands.py) 去引号后又执行数字转换，导致类型改变。评分器的精确匹配保留类型差异，因此能发现这个问题。

按以下顺序看这条链：

1. 在 `datasets/v1/tasks.jsonl` 搜索 `slots_017`，看 `inputs.initial_state`、`turns` 和 `checkpoints`。
2. 打开尝试文件的 `trace.events`，找到 `kind=generation` 的原始输出与解析命令。
3. 看 `CommandParser.parse`、`SetSlotCommand` 和 `clean_extracted_value`，确认类型在哪里改变。
4. 看 `result.first_failure` 的 `expected` 与 `actual`，再去 `graders/checkpoints.py` 找 `equals` 的比较实现。

看完应能解释：失败位于命令解析链；单纯修改提示词不能充分解决槽位类型处理问题。如果要修复，应先建立明确的槽位类型契约和开发回归，再验证实现。

## 5. 两周学习安排：每次都有产出

不必先补完所有框架教程。遇到 `async/await`、Pydantic 校验、SQLAlchemy Session、`patch` 和 LangGraph 条件边时，再结合当前调用补知识。

| 次序 | 主题与阅读入口 | 当天练习与完成标准 |
|---|---|---|
| 第 1 次 | [实测记录](PHASE_B_BASELINE.md)、[任务集说明](datasets/v1/README.md)、[CLI](__main__.py) | 运行数据校验和列表；说清 200 任务、806 尝试、1,397 次模型调用的区别 |
| 第 2 次 | [Agent.handle_message](../wj_ai/agent/agent.py)、[图构建](../wj_ai/agent/graph/builder.py)、[条件边](../wj_ai/agent/graph/edges.py) | 手画一次消息经过的节点；指出哪些地方循环、哪些地方等待下一轮输入 |
| 第 3 次 | [understand](../wj_ai/agent/graph/nodes/understand.py)、[生成器](../wj_ai/dialogue_understanding/generator/llm_generator.py)、[槽位解析](../wj_ai/dialogue_understanding/commands/slot_commands.py) | 按上面的真实失败走读；分清原始输出、解析命令、处理后的槽位 |
| 第 4 次 | [Tracker](../wj_ai/core/tracker.py)、[FlowPolicy](../wj_ai/policies/flow_policy.py)、[订单 Flow](../ecs_demo/data/flows/flow_order.yml) | 写出“修改地址”每轮的 active_flow、collecting 和关键槽位；解释帮助打断、取消、恢复的状态变化 |
| 第 5 次 | [订单 Action](../ecs_demo/actions/action_order.py)、[订单流程测试](../tests/test_order_receive_modification.py) | 跟通一个修改地址测试；标明确认前、取消后、提交后的数据库变化与用户归属 |
| 第 6 次 | [Task / TaskInput](tasks.py)、`datasets/v1/tasks.jsonl`、[沙箱](adapters/sandbox.py) | 为“取消确认后不写库”写一页任务草案，分开输入、检查点和允许副作用；暂不改冻结数据集 |
| 第 7 次 | [model_runner](model_runner.py)、[model_worker](workers/model_worker.py)、[ObservedLLM](adapters/llm.py) | 解释一次尝试如何进入子进程，超时如何保留证据，任务预算与全局预算有什么区别 |
| 第 8 次 | [AgentAdapter](adapters/agent.py)、[Trace](trace.py) | 从一份轨迹找出生成、处理、策略、Action、事务与会话保存；解释观察器为何不用 `tracker.to_dict()` |
| 第 9 次 | [grade](graders/checkpoints.py)、[评测器自身回归](checks/test_model_harness.py) | 运行 43 项评测器离线检查；任选一个“缺证据、额外写入、故障未触发”的用例，说明它为什么必须失败 |
| 第 10 次 | [分域报告](reports/phase-b-reviewed-baseline/summary.md)、`model_runner.summarize / regrade / compare_model`、[实施方案](IMPLEMENTATION_PLAN.md) | 用自己的话讲清通过率、重复稳定性、门禁和审核状态；写出 C 阶段需要替换的适配边界与验收项 |

第 1 次建议执行以下命令，都不调用真实模型：

```powershell
# 在项目根目录执行
& '.venv/Scripts/python.exe' -m harness validate-dataset
& '.venv/Scripts/python.exe' -m harness list --profile offline
& '.venv/Scripts/python.exe' -m harness list --profile model --split dev
& '.venv/Scripts/python.exe' -m harness run --profile smoke
```

第 9 次只运行评测器自身检查：

```powershell
& '.venv/Scripts/python.exe' -m harness run --profile offline --suite model_harness_integrity
```

需要完整离线回归时：

```powershell
& '.venv/Scripts/python.exe' -m harness run --profile offline
```

运行器默认创建新的报告目录，避免覆盖已有基线。`list --profile model` 只列任务；`run --profile model` 才会发起真实模型调用。以后做单任务诊断可以设置 `--repeat 1`，但这不满足普通 3 次、P0 5 次的重复门禁。

## 6. 整体设计路线：先收敛 B，再逐层扩展环境

![后续设计路线](diagrams/phase-b-roadmap.png)

[打开可缩放路线图](diagrams/phase-b-roadmap.svg)

```mermaid
flowchart LR
    B[B 巩固：人工审核、定位失败、开发回归与修复] --> C[C 真服务：MySQL / Redis / Neo4j]
    C --> D[D 真实用户路径：独立服务、浏览器与通道]
    D --> E[E 性能与 CI：负载、成本、故障与持续比较]
```

沿用现有 `Task → Adapter → Trace → Grader → Report` 协议，每次扩展一种真实环境，并复用业务预期。

| 阶段 | 设计重点 | 能证明完成的结果 |
|---|---|---|
| B 巩固 | 逐条审核业务标签；分别处理解析类型、订单路由、取消状态、持久化和回复；先确认七天边界与单一订单承接规则 | 业务预期获具名审核；修复有开发回归；重新测量受影响执行链，达到既有门禁 |
| C：真服务 | 为业务库、会话库和图检索建立专用测评实例及适配器；复用固定 fixture、原始查询 oracle 和每例重建 | 同一任务在 SQLite 与真库对照；事务回滚、归属隔离、TTL、重连和图实体关系都有证据 |
| D：真实用户路径 | 启动独立应用，驱动登录、文本、按钮、卡片、刷新和重连；核对 REST/WS 等通道行为 | 用户从登录到业务完成及会话恢复的实际路径通过；页面与数据库结果一致 |
| E：性能与 CI | 脚本模型测应用开销，真实模型测体验与成本；固定并发、版本和部署环境 | 分阶段 p50/p95/p99、吞吐、错误率、调用数和成本可追踪；回归能阻断发布 |

实施方案中 C～E 的目录是拟新增设计，`integration / e2e / performance` 目前还不是可执行 profile。当前可执行的只有 `offline / smoke / model`。

产品代码继续保持这些职责：

- 模型负责理解请求和生成命令；服务端与 Action 负责身份、归属和提交资格。
- Flow 管理多轮步骤、确认、取消与恢复；Action 在提交时重新检查业务条件。
- 业务数据、会话状态、检索数据分别由各自存储边界管理，并有独立结果核对。
- NLG 处理表达，事实、金额、订单号和结构化按钮需要保持一致。
- Harness 持续验证每一层及整条任务链，预期和业务实现分别维护。

## 7. 这次设计最值得掌握的决策

| 决策 | 为什么这样设计 |
|---|---|
| Task 与 TaskInput 分开 | 执行器和模型拿到正常业务输入，标签与评分规则留在评分侧 |
| 真业务实现 + 可替换边界 | 能测到实际 Flow、Action 和解析缺陷，又能控制数据、故障和外部依赖 |
| 每次重建数据 | Action 内部 commit 之后，下一次尝试仍从同样的初始状态开始 |
| 每轮核对数据差异 | 即使终态碰巧正确，也能发现确认前提前写入、取消后残留或额外副作用 |
| 被动观察 | 记录过程不应改变流程；本项目 `tracker.to_dict()` 会提交当前轮次，需要专用快照 |
| 分开报告准确率和稳定性 | 761/806 描述尝试结果，189/200 描述每次都通过的任务；不能互相替代 |
| 指纹校验与重评分 | 只改标签或评分规则时可重用兼容轨迹；改输入需重跑对应任务，改执行代码/模型/Prompt 需重新测量 |
| 人工审核单独设门禁 | 代码能运行、模型达到草案标签、业务确认标签，分别有清晰的状态 |

读报告时再记住三点：1,397 是应用层模型调用数，806 是任务尝试数；一个多轮任务可以调用模型多次。97.31% 的 NLU 指标只覆盖具备独立命令预期且实际调用模型的测量，不等于全部业务完成率。没有配置价格时金额为未知，不能把 Token 记录直接当作零费用。

完成这条学习路线的标准：你能从任意一个失败的 `attempts/*.json` 找到最早偏离预期的轮次和层级，定位对应源码，说明需要修实现、澄清业务标签还是补环境验证，并为下一阶段写出明确的输入与验收条件。
