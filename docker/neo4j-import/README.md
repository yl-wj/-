# Neo4j 数据导入目录

本目录通过卷映射到 Neo4j 容器的 `/import` 目录，`neo4j-init` 服务会在
数据卷为空时自动执行：

```bash
neo4j-admin database load neo4j --from-path=/import --overwrite-destination=true
```

当前包含：

- `neo4j.dump`：知识图谱数据（来自本机
  `D:\neo4j\import\neo4j.dump`，由 `neo4j-admin database dump` 导出，
  Neo4j 5.26.9 版本）。

## 手动重新导入（覆盖容器内图谱）

```powershell
# 1. 停止在跑的 neo4j 容器（数据库必须离线才能 load）
docker compose stop neo4j

# 2. 用一次性容器把 dump 覆盖导入数据卷
docker compose run --rm --no-deps --entrypoint neo4j-admin neo4j `
  database load neo4j --from-path=/import --overwrite-destination=true --verbose

# 3. 重新启动并补建向量/全文索引
docker compose start neo4j
docker compose run --rm --no-deps init
```

## 从本机 Neo4j 导出新 dump（数据有更新时）

```powershell
# 先停止 Windows 服务 neo4j，再执行（示例）
Stop-Service neo4j
& D:\neo4j\neo4j-community-5.26.9\bin\neo4j-admin.bat database dump neo4j --to-path=D:\neo4j\import
Start-Service neo4j
# 然后把新 neo4j.dump 覆盖到本目录，按上面的步骤重新导入
```
