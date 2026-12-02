# 2026-11-07 微调学习档案

从 [学习记录](学习记录.md) 开始阅读。

- [真实实验参数和指标](experiments.json)
- [模型位置、大小和权重校验值](model_inventory.json)
- [所有逐步训练日志](all_training_log_events.jsonl)
- `runs/`：三次训练的原始记录。
- `evaluations/`：四组验证预测。
- `reports/`：评分、逐题变化和数据扩充记录。
- `datasets/`：与真实训练清单哈希核对过的两版数据。
- `source_snapshot/`：实际训练 / 评测脚本和准备代码快照。

适配器权重保留在 Ubuntu 的原训练目录。这里归档元数据和学习证据，不是模型权重副本。
