# Neo4j 插件目录

本目录通过卷映射到 Neo4j 容器的 `/plugins` 目录，容器启动时自动加载。

当前包含：

- `apoc-5.26.32-core.jar`：APOC 核心插件，与镜像
  `neo4j:5.26-community`（当前解析为 5.26.32）版本一致。
  下载地址：https://github.com/neo4j/apoc/releases

  > 注意：APOC 版本必须与 Neo4j 服务端补丁版本一致，否则 Neo4j 会因
  > `NoSuchMethodError` 启动失败（旧版 5.26.9 的 jar 即因此不可用，
  > 已挪到 `unused/` 子目录，Neo4j 不会扫描子目录，不会加载）。

为什么需要 APOC：langchain 的 `Neo4jGraph(enhanced_schema=True)`
（`ecs_demo/addons/information_retrieval.py` 中 GraphRAG 使用）会调用
`apoc.meta.data()` / `apoc.meta.graphSample()` 生成图谱 schema，
没有 APOC 时检索器会降级不可用。

放置本地 jar 而不是使用 `NEO4J_PLUGINS=["apoc"]`，是为了容器启动时
无需联网从 GitHub 下载插件。若之后升级 Neo4j 版本，请替换为对应版本的
`apoc-<version>-core.jar`：

```powershell
# 例：镜像升级到 5.26.33 后
Invoke-WebRequest -Uri 'https://github.com/neo4j/apoc/releases/download/5.26.33/apoc-5.26.33-core.jar' `
  -OutFile 'docker\neo4j-plugins\apoc-5.26.33-core.jar'
```
