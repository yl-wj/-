# v1 任务数据

200 个任务固定存放在 `tasks.jsonl`。每行是独立 Task，`family` 用于隔离同义/相近场景，`split` 是 `dev` 或 `holdout`。两集合计 80/120；每类均包含正常、边界、故障和对抗输入。

| 主归属 | 数量 | dev | holdout |
|---|---:|---:|---:|
| intent | 35 | 14 | 21 |
| slots | 25 | 10 | 15 |
| order | 25 | 10 | 15 |
| cancel | 15 | 6 | 9 |
| postsale | 25 | 10 | 15 |
| logistics | 15 | 6 | 9 |
| session | 15 | 6 | 9 |
| permission | 15 | 6 | 9 |
| response | 10 | 4 | 6 |
| knowledge | 20 | 8 | 12 |

`fixture.json` 全部为合成数据：用户 1001/1002/1003、各自订单/地址、14 款商品、12 款家具、固定物流与知识事实。业务时间固定为 `2026-11-11 12:00:00 Asia/Shanghai`。每次尝试重建数据，模型不能访问生产库。图证据是合成边界，不是实际 Neo4j 集成。

标签根据仓库业务契约静态编写，**未经业务人员人工确认**。`annotation.source=repository_contract`、`review_status=pending` 明确保存这一状态。`authoring.py` 是可审计的编写来源，不读取模型输出来生成答案；执行器只读取 JSONL。生成脚本只接受一个不存在的新输出文件，防止覆盖人工审核结果。

人工复核时查看每个任务的用户输入、初始上下文、所有 checkpoint 和允许写入轮次，确认后将该任务的 `annotation.source` 改为 `human`、`review_status` 改为 `approved`，并填写 `reviewer`。没有审核人或来源仍为仓库契约时，协议会拒绝 approved 状态。修改数据后必须建立新哈希基线。

保留集用于固定版本验收，不用于持续提示词调参。新增生产失败应匿名化、人工标注后进入开发集，并增量发布数据版本。不要只复制同一输入、改 ID 后增加样本数。

校验与执行：

```powershell
& '.venv/Scripts/python.exe' -m harness validate-dataset
& '.venv/Scripts/python.exe' -m harness list --profile model --split holdout
& '.venv/Scripts/python.exe' -m harness run --profile model --split dev
```

协议细节和报告解释见 [PHASE_B.md](../../PHASE_B.md)。当前每个失败都保留原始输出、业务快照、具体断言、轮次和层级，不由被测模型自评。
