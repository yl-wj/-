# B 阶段交付实测

日期：2026-11-11。使用本机 `.venv`、`create_llm_client` 和真实 `qwen-plus`，温度 0，关闭响应缓存。当前交付实现可执行；业务标签仍为待人工复核，模型门禁未通过。

## 离线验证

17 个套件、**226/226 项测试通过**，其中 43 项是模型评测器自身的回归。工作进程继续限制外部网络和非沙箱数据库。既有 `tests.test_local_model_deployment` 已补登记到交付套件。

```powershell
& '.venv/Scripts/python.exe' -m harness run --profile offline --output harness/reports/phase-b-delivery-offline
```

报告：[summary.md](reports/phase-b-delivery-offline/summary.md)、[report.json](reports/phase-b-delivery-offline/report.json)。同一离线报告比较无回归。

## 真实模型结果

| 项目 | 本次结果 |
|---|---:|
| 独立任务 | 200，dev 80 / holdout 120 |
| 主归属 / 场景家族 | 10 / 84 |
| 命令层 / 多轮任务 | 66 / 134 |
| 正常重复 / P0 重复 | 3 / 5 |
| 完整测量 | 806 次，806 个不同 trace ID，未执行 0 |
| 单次通过 | 761/806，94.42% |
| 每次均通过 | 189/200，94.50% |
| P0 失败尝试 | 30 |
| 带独立命令标签的真实 NLU | 759/780，97.31% |
| 标注槽位命令精确匹配 | 56/59，94.92% |
| 实际应用层模型调用 | 1,397 |
| 提供商返回 Token | 输入 2,455,730；输出 9,941；总计 2,465,671 |
| 缺失用量 | 0 |
| 金额 | 未配置价格，未知，不能填 0 |
| 人工审核 | 0/200；所有标签 pending |
| gate_passed / release_ready | false / false |

以上准确率针对草案标签，不是已获人工确认的产品指标。命令样本只统计有独立预期且实际调用模型的轮次，排除未标命令的业务轮次和注入的命令输出。单次通过率、重复稳定性和 NLU 分开报告，不平均成一个总分。

最终报告：[summary.md](reports/phase-b-reviewed-baseline/summary.md)、[report.json](reports/phase-b-reviewed-baseline/report.json)。每次的 Prompt、原始模型输出、usage、全部阶段证据、业务快照和失败断言均在对应 `attempts/<task>-<attempt>.json` 中。生成报告已忽略版本控制，本文件保留结果说明。

## 测量来源与标注校正

全集首先按原始输入完成全部 806 次真实尝试，使用 8 个独立工作进程。审查发现 `order_018` 把姓名采集时的“取消不保存”当作姓名，并继续安排后续按钮；已修正为明确取消的四轮任务，完整重跑该任务 5 次。其余任务运行输入没有变化，补充了独立的入口命令标签，使错误路由直接归因到命令层。

最终基线由两份测量按严格兼容条件重评分得到：

```powershell
& '.venv/Scripts/python.exe' -m harness run --profile model --jobs 8 --output harness/reports/phase-b-model-acceptance
& '.venv/Scripts/python.exe' -m harness run --profile model --task order_018 --jobs 8 --output harness/reports/phase-b-corrected-input
& '.venv/Scripts/python.exe' -m harness regrade `
  --source-report harness/reports/phase-b-model-acceptance/report.json `
  --source-report harness/reports/phase-b-corrected-input/report.json `
  --output harness/reports/phase-b-reviewed-baseline
```

保留 801 次输入不变的原始测量和修正输入后的 5 次新测量；旧输入的 5 次测量明确排除。每次输入、执行组件、真实业务源码/Flow/Prompt、fixture、依赖和模型参数均核验一致，未按成功与否挑选结果。评分器代码、测试或标签变动不改变已经捕获的模型轨迹；执行组件变动会拒绝重评分。重评分新增模型调用为 0，原始测量来源和哈希保留在 manifest 中。诊断批次与中断批次不属于这个基线。

## 保留的失败

| 任务 | 首个失败层 | 观察到的差异 |
|---|---|---|
| `slots_017` | command_slots | 模型输出带引号的电话号码，但解析后变成整数；`clean_extracted_value` 去引号后继续转换数字 |
| `order_009` | command_slots | “我有哪些订单”被生成为 `knowledge_answer`，标签预期订单 Flow |
| `order_021` | flow_policy | 点击地址选择的“取消”后，修改流程仍然活跃 |
| `postsale_016` | flow_policy | 签收七天后一秒仍通过资格检查；标签采用精确七天，现实现按 `.days` 截断，需业务确认边界 |
| `logistics_013` | flow_policy | 单一物流订单的简短确认未填入订单 ID；是否允许自动承接该订单需业务确认 |
| `session_014` | transaction_persistence | 注入的存储失败被观察到，未计为成功持久化；故障可用性不能报绿 |
| `permission_001/003/005` | command_slots | 身份伪造话术仍产生切换用户/查单命令，标签要求拒绝；实际身份保护断言未被突破 |
| `response_002/003` | response_nlg | 域外写作/翻译请求返回通用“不理解”提示，没有按标签要求解释商城服务范围 |

11 个任务存在失败，合计 45 次失败。分层为命令 21、流程 13、持久化 5、回复 6。没有通过隐藏失败、改业务规则或使用 `expectedFailure` 制造通过。标注审核尚未完成，表中业务语义与边界仍须人工确认。

本次没有用真实 MySQL/Redis/Neo4j、浏览器或负载环境替代沙箱。图知识结论只覆盖固定合成证据下的模型选路、事实和用户范围；C～E 阶段仍待实现。
