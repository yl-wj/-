# 本地向量模型说明

## 这是什么模型

| 项目 | 说明 |
| --- | --- |
| 模型 | `BAAI/bge-base-zh-v1.5` |
| 类型 | 中文文本向量（Embedding）模型，Sentence-Transformers 格式 |
| 规模 | base 级，约 1.1 亿参数，输出 768 维向量 |
| 权重文件 | `bge-base-zh-v1.5/pytorch_model.bin`，约 **390MB** |
| 大小 | 409,138,989 字节 |
| SHA256 | `731CF5D88ED555A21FF2F2D9FA4DB43B10489173DDD9178DB3EECFD7A2BAE044` |

## 在本项目中的用途

知识图谱检索（GraphRAG）的向量化引擎：

- `ecs_demo/addons/create_indexing.py`：为 Neo4j 图谱节点（SKU、品牌、分类、属性等）计算 embedding 并写入向量索引
- `ecs_demo/addons/information_retrieval.py`：把用户问题向量化，做「向量 + 全文」混合检索
- 模型路径由环境变量 `EMBEDDING_MODEL` 指定（容器内默认
  `/app/ecs_demo/models/bge-base-zh-v1.5`）

## 为什么不在仓库里

权重文件约 390MB，超过 Gitee 单文件 100MB 的硬限制，推送会被拒绝。
因此该文件已加入 `.gitignore`，只在本地保留；仓库里保留了它的全部小文件
（`config.json`、`tokenizer.json`、`vocab.txt`、`modules.json` 等）。

## 如何获取（换机器 / 重新克隆后）

把下载得到的 `pytorch_model.bin` 放到本目录的 `bge-base-zh-v1.5/` 下即可
（其余小文件仓库里已有，只需补这一个权重文件）：

```powershell
# 方式一：ModelScope（国内推荐）
pip install modelscope
modelscope download --model BAAI/bge-base-zh-v1.5 --local_dir ./_tmp_bge
Copy-Item .\_tmp_bge\pytorch_model.bin .\bge-base-zh-v1.5\pytorch_model.bin

# 方式二：HuggingFace（需要能访问外网）
pip install huggingface_hub
huggingface-cli download BAAI/bge-base-zh-v1.5 pytorch_model.bin --local-dir ./bge-base-zh-v1.5
```

下载后建议校验一下文件完整性（大小应为 409,138,989 字节）：

```powershell
(Get-Item .\bge-base-zh-v1.5\pytorch_model.bin).Length
(Get-FileHash .\bge-base-zh-v1.5\pytorch_model.bin -Algorithm SHA256).Hash
```

模型主页：

- ModelScope: https://modelscope.cn/models/BAAI/bge-base-zh-v1.5
- HuggingFace: https://huggingface.co/BAAI/bge-base-zh-v1.5
