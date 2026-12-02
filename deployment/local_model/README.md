# 本地模型与客服项目部署

## 当前部署

| 组件 | 位置/地址 |
|---|---|
| 应用与调试页面 | `http://127.0.0.1:5005/inspect` |
| 本地命令模型服务 | `http://127.0.0.1:8765/v1/chat/completions` |
| 模型名称 | `customer-command-20261108` |
| 模型适配器 | `finetune/artifacts/models/command-2026-11-08/adapter/` |
| 基础模型 | Windows `E:/AImodels/Qwen3-4B-Instruct-2507`；Ubuntu `/mnt/e/AImodels/Qwen3-4B-Instruct-2507` |
| 模型环境 | Ubuntu-24.04，`/home/wangjie/qwen-finetune/.venv/bin/python` |
| 应用环境 | 项目 `.venv/Scripts/python.exe` |
| MySQL | 原有MySQL80服务，localhost:3306 |
| Neo4j | 原有 `D:/neo4j/neo4j-community-5.26.9`，localhost:7687 |
| Neo4j专用Java运行时 | `deployment/local_model/runtime/java21/` |
| 日志 | `deployment/local_model/logs/` |

## 模型包与基座的整合方式

已校验原模型ZIP中的权重与提示词，和项目当前使用的适配器、提示词完全一致。启动时加载项目内 `adapter/`，由适配器配置中的本地路径同时读取基础模型。无需手工把两个权重文件拼接，也无需再解压一次。基础模型继续使用E盘已有文件，避免重复复制完整基座。

适配器SHA256：`17ca881e7fe7bd259d597350be57e313e37bca9feb9424d2aa7312ed6ba8f289`。启动器还会核对活动提示词是否与验收版本一致。

模型服务使用已验收的4-bit加载、贪心生成、2560上下文预算和最多128个输出token。请求串行执行；超长输入会报错，不会静默截断。仅监听本机127.0.0.1。

## 配置职责

- `config.yml`：只有命令生成器引用 `command_local`。
- `endpoints.yml`：本地命令模型和其它模型分开配置，密钥继续从现有环境变量读取。
- `app.py`：使用项目当前业务源码和专用配置启动服务。
- `server.py`：在Ubuntu显卡环境加载本地适配器，提供OpenAI兼容的非流式命令接口。
- `launch.py`：Windows端可重复启动/检查服务，后台进程使用隐藏窗口。
- 自然语言回复使用项目已有模板，当前专用配置关闭了自由重述，以免把命令适配器用于生成聊天回复。
- 商品/知识回答与图查询继续沿用原有独立配置，其中知识回答或GraphRAG生成仍可能调用现有云端模型；本次部署不是全系统离线化。

原有 `ecs_demo/config.yml`、`ecs_demo/endpoints.yml` 和原模型包保留。日常请使用项目根目录的新启动入口；旧 `wj run` 仍可能选择历史模型包，不能代替此入口。

## 已验证

- 原ZIP、导出适配器和活动提示词校验一致。
- MySQL业务库连接正常；Neo4j连接正常，读取到271个节点。
- 真实登录与调试页面正常。
- 能力介绍、订单查询、物流查询、售后起始请求和商品目录查询均通过真实应用API。
- 页面使用的已登录WebSocket完成连接并收到了机器人回复。
- 上述联调实际触发本地训练模型6次推理。
- 57项原有相关测试和1项新增部署行为测试分批通过。新增测试覆盖旧业务包不会覆盖当前本地模型，以及输出长度、超时会传递到命令生成器。
- 两项旧测试曾逐字匹配旧提示词，已更新为检查当前规范值映射、退款/退货/换货语义，以及真实待确认状态，售后确认与提交保护断言保留。

联调仅查询业务数据和启动会话，没有提交售后、取消订单或修改收货信息。售后起始请求中，当前样例订单不符合申请条件时会正常返回无可申请订单的业务提示。

## 重复启动与检查

在项目根目录双击 `启动本地客服.cmd`，或：

```powershell
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py start
.\.venv\Scripts\python.exe -B .\deployment\local_model\launch.py status
```

启动器复用当前正确的模型服务；端口被无关进程占用时会退出，不会关闭其它程序。MySQL需保持现有服务运行，Ubuntu训练环境、原基座和原Neo4j目录需保留。本次不设置开机自动运行。

`verify.py` 可手动重跑真实联调，使用已有管理员账号建立测试会话，并进行只读业务查询。账号密码若已改变，应按项目现有测试账号修改验证配置；不要重置账号或覆盖业务数据。

修改前的项目文件在 `backups/`，训练/验收日期档案保留。日志中的先前启动失败记录也保留；当前状态以健康接口和部署验证报告为准。

## Java修复来源

原系统Java缺少 `java.security`，导致Neo4j无法启动。本次从官方Adoptium发布源下载并校验Java 21运行时，只放在项目部署目录，未改变系统Java。来源和SHA256在 `runtime/java21-package.json`。

Neo4j 5.26支持Java 17/21，见[Neo4j官方运行要求](https://neo4j.com/docs/operations-manual/current/installation/requirements/)。
