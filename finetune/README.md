# 客服模型微调与训练记录

当前已完成Qwen3-4B客服命令模型的本机4-bit QLoRA训练。最终模型与配套提示词在现有合成数据上达到验收门槛，已接入项目本地客服服务。

## 本地部署

已完成本地部署，访问 <http://127.0.0.1:5005/inspect>。重复启动使用项目根目录 `启动本地客服.cmd`；[部署说明](../deployment/local_model/README.md)。下方按日记录保留训练归档时的历史状态。

## 统一入口

- **最新训练整合**：[2026-11-08学习记录](learning_records/2026-11-08/学习记录.md)
- **加载模型/继续训练**：[操作说明](learning_records/2026-11-08/模型加载与继续训练.md)
- **最终模型**：[模型说明](artifacts/models/command-2026-11-08/README.md)
- **最终推理配置**：[配置](configs/inference.command-2026-11-08.json)
- **昨日环境搭建与训练**：[2026-11-07学习记录](learning_records/2026-11-07/学习记录.md)

## 当前结果

验证85/85、原测试回归85/85、专项回归32/32，P0和硬规则错误均为0。最终采用第三轮第34步检查点与指定提示词。原测试和专项题曾参与诊断，最终成绩按回归统计，不作为盲测或线上成功率。

## 目录分工

| 目录 | 内容 |
|---|---|
| `learning_records/日期/` | 按日学习记录、实验索引、日志、原始报告与源码快照 |
| `artifacts/models/` | 选定模型的导出适配器与配套提示词 |
| `artifacts/runs/日期/` | 每轮训练原始权重、配置、指标与检查点 |
| `artifacts/evaluations/日期/` | 每次真实评测的逐题预测和评分 |
| `artifacts/datasets/日期/` | 历史提示词/数据版本快照 |
| `artifacts/exports/` | 可分发模型包 |
| `data/snapshots/日期/` | 完整种子快照 |
| `data/expansions/` | 新增训练样本 |
| `configs/prompts/` | 按版本保留的提示词 |
| `scripts/日期/` | 当天实际训练、评测和模型加载入口 |

根目录旧训练脚本、`versions.json`及LLaMA-Factory配置保留用于历史参考，不能代表当天实际Unsloth环境。最新入口见上方日期文档。原活动数据和业务提示词保留，新版在日期快照中独立保存，防止旧提示词配到新模型。

本次整合前的README保存在[备份](learning_records/2026-11-08/source_snapshot/README.before-integration.md)。原始模型继续位于`E:/AImodels/Qwen3-4B-Instruct-2507`。
