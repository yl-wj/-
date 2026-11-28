# 项目全局 Harness 测评

目标是验证整个客服系统是否正确完成用户任务：理解请求、维护流程、调用动作、读写正确的数据、执行身份约束，最后返回与业务结果一致的回复。商品检索只是其中两个套件。

本目录包含**全局离线基线和数据驱动的真实模型评测**。B 阶段提供 200 个标注任务、真实 Agent 适配器、阶段轨迹和独立评分器。真实数据库集成、真实浏览器和负载压测仍属 C～E 阶段。任务预期根据仓库业务契约编写，人工复核状态单独记录，不能将未复核标签当成已获业务确认。

## 从哪里开始

| 文件 | 内容 |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 被测项目架构、Harness 分层、隔离和评分方式 |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | 全局覆盖矩阵、数据、指标、排期和验收 |
| [suites.yml](suites.yml) | 当前可执行的 17 个全局离线套件及实际代码入口 |
| [PHASE_B.md](PHASE_B.md) | B 阶段执行方法、协议、预算、分层评分和官方文档依据 |
| [PHASE_B_BASELINE.md](PHASE_B_BASELINE.md) | B 阶段实际测量、逐层失败与人工标签复核状态 |
| [datasets/v1/README.md](datasets/v1/README.md) | 200 个任务、80/120 拆分与标签审核说明 |
| [scenarios/project_acceptance.yml](scenarios/project_acceptance.yml) | 后续多轮模型/集成测评的任务规格示例；当前不执行 |
| [BASELINE.md](BASELINE.md) | 本机实测结果、已发现的问题和测评范围 |

## 当前统一入口

在项目根目录运行，使用当前虚拟环境：

```powershell
# 查看全部套件
& '.venv/Scripts/python.exe' -m harness list

# 全局离线测评：包含业务、权限、会话、检索、NLG、接口、前端和交付
& '.venv/Scripts/python.exe' -m harness run --profile offline

# 较快的基础冒烟；范围小于全局离线测评
& '.venv/Scripts/python.exe' -m harness run --profile smoke

# 排查一个业务域，或按 tag 选择（多个 tag 按或匹配）
& '.venv/Scripts/python.exe' -m harness run --suite postsale_workflow
& '.venv/Scripts/python.exe' -m harness run --tag order

# 重复执行，每次使用新的工作进程和测试数据
& '.venv/Scripts/python.exe' -m harness run --repeat 3 --output harness/reports/repeated-run

# 比较两个同范围报告，逐条指出由通过变为失败的测试
& '.venv/Scripts/python.exe' -m harness compare harness/reports/before/report.json harness/reports/after/report.json
```

支持 `offline`、`smoke` 和 `model` 三个可执行 profile。`integration`、`e2e`、`performance` 尚未实现。

真实模型评测使用进程环境中的凭据，默认复用项目的 `qwen-plus`，不会读取部署端点中的数据库或凭据：

```powershell
# 不调用模型，验证 200 个任务、配额、每轮检查点和家族隔离
& '.venv/Scripts/python.exe' -m harness validate-dataset
& '.venv/Scripts/python.exe' -m harness list --profile model --split dev

# 全集：普通任务3次、P0任务5次；每次重建SQLite和JSON会话
# 默认串行；没有全局金额/Token上限时可用 --jobs 4 加快功能评测
& '.venv/Scripts/python.exe' -m harness run --profile model --jobs 4

# 快速诊断（一次运行不会被报告为重复稳定性门禁通过）
& '.venv/Scripts/python.exe' -m harness run --profile model --task intent_001 --repeat 1
& '.venv/Scripts/python.exe' -m harness run --profile model --domain order --split holdout

# 总Token预算；全局预算要求 --jobs 1。预算耗尽后仍记录其余样本失败
& '.venv/Scripts/python.exe' -m harness run --profile model --max-run-tokens 200000
```

OpenAI / 兼容接口可设置 `HARNESS_LLM_PROVIDER=openai`、`HARNESS_LLM_MODEL`、`HARNESS_API_KEY_ENV=OPENAI_API_KEY`。自部署端点通过 `HARNESS_API_BASE_ENV` 指定持有端点 URL 的环境变量名。详见 [B 阶段说明](PHASE_B.md)。

退出码：`0` 表示所选范围全部通过；`1` 表示测评失败；`2` 表示配置或运行器错误。空范围、工作进程超时、测试数低于清单要求、跳过测试和缺少 Node 都不会报成功。指定报告目录必须不存在，避免覆盖基线。

## 运行依赖

Python 依赖沿用项目的 `requirements-wj.txt`，不新增线上依赖：

- `unittest`、`subprocess`、`tempfile` 是标准库，负责异步测试、进程和隔离目录。
- `pydantic`、`pyyaml` 负责套件协议校验。
- `sqlalchemy` 和 Python 自带 SQLite 支撑业务动作测试。
- `fastapi`、`httpx` 支撑进程内 HTTP/WebSocket 测试。
- 现有 LangGraph、LangChain、Jinja2 和业务依赖用于加载真实实现；offline 使用脚本模型，model 使用真实模型。
- 前端契约套件另需 PATH 中可用的 Node.js。本机已有 Node，Node 依赖不属于 pip 清单。

离线工作进程拦截常规 Python TCP/UDP 连接和非 SQLite 的 SQLAlchemy 连接；Windows asyncio 自用的 socketpair 单独放行。连接违规即使被业务代码捕获，套件也会失败。该机制用于防止测试误连服务，不是对不可信测试代码的安全沙箱。现有 Node 套件只执行 VM 中的前端脚本。

offline 不会自动发现或运行 `ecs_demo/tests/test_gen_data.py`，不会加载生产数据库初始化脚本，不会调用付费模型。model 只允许每次尝试创建的 SQLite 引擎，模型凭据由环境提供。

## 报告怎么读

```text
harness/reports/<run>/
├── summary.md          # 各业务域是否通过、测试数、耗时和失败项
├── report.json         # 统一结果、代码与依赖指纹、逐测试断言/堆栈
├── details/<suite>.json
└── logs/<suite>.stdout.log / <suite>.stderr.log
```

重复运行的单次明细在 `repeat-1/`、`repeat-2/` 等目录，总报告仍在顶层。生成报告默认忽略，不随代码提交。

报告记录 Git 版本与工作区状态、套件配置哈希、被测代码/提示词/Flow 哈希和实际依赖版本。`requirements-wj.txt` 使用较宽的版本范围，只记录文件内容不足以复现环境，因此同时记录安装版本；这还不等同于完整锁文件。

当前耗时包含进程启动与模块导入，不能解读为真实模型响应时间。当前通过率是**已登记功能用例通过率**，也不能解读为项目覆盖率或真实模型准确率。

## 怎样新增测评

1. 用例放在 `harness/checks/test_*.py`；已有可靠测试继续放在 `tests/`，无需复制。
2. 断言优先检查数据库终态、槽位、流程栈、身份和结构化输出；不要只断言回复含“成功”。
3. 在 `suites.yml` 登记所属业务域、入口、最少测试数、超时和 profile。
4. 运行目标套件，再运行全局 `offline`；失败必须保留原因，不能用跳过或放宽断言制造通过。
5. 新增真实模型或真库适配器时，按架构与实施方案扩展，不能去掉当前默认离线边界。
