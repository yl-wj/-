# 客服模型微调准备包

## 已完成的本机训练与学习记录

- [2026-11-07：环境搭建、三轮训练、评测与模型位置](learning_records/2026-11-07/学习记录.md)
- [实验参数与结果索引](learning_records/2026-11-07/experiments.json)
- [三版适配器的实际位置和文件校验值](learning_records/2026-11-07/model_inventory.json)

2026-11-07 实际采用 Ubuntu + Unsloth 的 4-bit QLoRA，完成 20、56、134 步三次训练。
下文是早期准备包说明，其中 LLaMA-Factory 配置和依赖计划不等于当天实际运行环境；真实环境与参数以日期档案中的环境快照和 run_config.json 为准。


所有材料都在本目录，与 `harness/` 同级。这里准备数据、配置和评测工具；GPU 训练、模型下载、付费推理及部署由你后续手动执行。

推荐先做 **命令生成 SFT + LoRA**：把中文请求转换为现有 Flow/槽位命令。候选基座为 `Qwen/Qwen3-4B-Instruct-2507`，使用非思考模板。另提供独立的 NLG 和检索专项数据，不默认混进命令适配器。

| 入口 | 内容 |
|---|---|
| [DESIGN.md](DESIGN.md) | 优先级、模型职责、现有系统限制、上线标准 |
| [DATA_SPEC.md](DATA_SPEC.md) | 数据格式、分组隔离、标注与扩充规则 |
| [RUNBOOK.md](RUNBOOK.md) | 环境、训练、合并、推理、接入和回滚步骤 |
| [configs](configs/) | LoRA/QLoRA、合并、端点与验收配置 |
| [data/seeds](data/seeds/) | 可审查的合成种子，包含标签和状态上下文 |
| [BASELINE.md](BASELINE.md) | 本机实际准备与验证结果，不是模型准确率 |
| [SOURCES.md](SOURCES.md) | 官方资料和锁定的训练框架版本 |

在项目根目录，用现有项目虚拟环境准备材料：

```powershell
# 已提供种子；只有需要重新生成默认种子时才使用 seed --overwrite
& '.venv/Scripts/python.exe' -m finetune build
& '.venv/Scripts/python.exe' -m finetune validate
& '.venv/Scripts/python.exe' -m unittest discover -s finetune/tests -v

# 生成包含微调准备检查的 Harness 清单，不修改原 Harness 默认边界
& '.venv/Scripts/python.exe' -m finetune harness-registry
& '.venv/Scripts/python.exe' -m harness run --registry finetune/artifacts/harness/suites.yml --suite finetune_data_contract
```

准备好的训练文件在 `artifacts/datasets/`，训练配置在 `configs/`。这些命令不会训练模型，也不会连接业务数据库或调用云模型。生成物默认忽略，可从版本化种子和提示词重建。

种子均为本项目任务设计的合成样本，`human_reviewed: false`。它们可以用于流程冒烟和首轮实验；正式微调前按数据规范人工抽查并补充真实失败的脱敏标注。仅扩大合成样本数量不能证明真实客服成功率提高。
