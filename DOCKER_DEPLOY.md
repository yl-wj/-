# Docker 一键部署说明

一个命令拉起全部服务：**MySQL（业务库） + Neo4j（GraphRAG 知识图谱） + 应用服务（后端 API + 前端调试台）**。

## 部署架构

| 服务 | 容器名 | 镜像 | 端口（宿主机） | 作用 |
| --- | --- | --- | --- | --- |
| `mysql` | `ecs-mysql` | `mysql:8.0` | 3306 | 订单 / 物流 / 售后业务数据（库名 `ecs`） |
| `neo4j-init` | `ecs-neo4j-init` | `neo4j:5.26-community` | — | 一次性任务：数据卷为空时导入 `neo4j.dump` |
| `neo4j` | `ecs-neo4j` | `neo4j:5.26-community` | 7474 / 7687 | GraphRAG 知识图谱（含 APOC 插件） |
| `init` | `ecs-init` | `llm-customer-service` | — | 一次性任务：建库建表、造模拟数据、建向量/全文索引 |
| `app` | `ecs-app` | `llm-customer-service` | 5005 | **后端** FastAPI（REST + WebSocket） + **前端** `/inspect` 调试台 |

说明：本项目没有独立的前端工程，前端页面就是 `wj_ai/api/templates/inspect.html`，
由后端 FastAPI 直接在 `http://localhost:5005/inspect` 提供，因此前端、后端在同一个
`app` 容器中启动。

启动顺序：`mysql`、`neo4j` 就绪 → `init` 初始化 → `app` 启动（`docker compose ps` 可见）。

## 前置要求

- Docker Desktop（Windows）/ Docker Engine + Compose v2（`docker compose version` 能输出版本即可）
- 首次构建需拉取基础镜像与 Python 依赖；国内网络建议给 Docker 配置镜像加速
  （Docker Desktop → Settings → Docker Engine，`registry-mirrors`），
  pip 可用 `--build-arg PIP_INDEX_URL=...` 换源（见下文）

## 一键部署

```powershell
cd D:\Python-Project\llm_customer_service

# 构建镜像并启动全部服务（首次约 10~20 分钟，取决于网络）
docker compose up -d --build

# 查看启动状态（app 变成 healthy 即部署完成）
docker compose ps

# 跟踪应用日志
docker compose logs -f app
```

部署完成后访问：

| 入口 | 地址 |
| --- | --- |
| 前端调试台（聊天 / 流程 / 槽位可视化） | http://localhost:5005/inspect |
| 后端 API 文档（Swagger） | http://localhost:5005/docs |
| 健康检查 | http://localhost:5005/health |
| Neo4j Browser | http://localhost:17474（用户 `neo4j`，密码见 `.env`） |
| MySQL | `localhost:13306`，用户 `root`，库 `ecs`，密码见 `.env` |

端口说明：本机已安装的 MySQL(3306) / Neo4j(7474、7687) 服务占用了默认端口，
因此 `.env` 中把容器端口映射改成了 `13306 / 17474 / 17687`，互不冲突；
容器之间通过 Docker 内部网络通信，不依赖这些宿主机端口。

## 配置说明

所有密码与 API Key 集中在项目根目录 `.env`（`docker compose` 自动读取）：

```ini
DASHSCOPE_API_KEY=sk-...        # 通义千问 API Key
NEO4J_PASSWORD=你的Neo4j密码
MYSQL_PASSWORD=你的MySQL密码
```

可选的端口/镜像覆盖项也在 `.env` 中（`APP_PORT`、`MYSQL_PORT`、`NEO4J_HTTP_PORT`、
`NEO4J_BOLT_PORT`、`MYSQL_IMAGE`、`NEO4J_IMAGE`）。

GraphRAG（知识图谱问答）生成 Cypher 用的通义模型通过 compose 环境变量
`GRAPHRAG_LLM_MODEL` 配置，默认 `qwen3-coder-flash`（原代码写死的
`qwen3-coder-plus-2025-07-22` 快照已被 DashScope 下线，会报 404 Model not exist）。

pip 换源构建（国内网络）：

```powershell
docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
docker compose up -d
```

## 数据与初始化行为

### MySQL（每次启动都会检查）

`init` 容器执行 `ecs_demo/init_db.py`（幂等建库建表 + 基础字典数据）；
若 `order_info` 表为空，再执行 `ecs_demo/gen_data.py` 生成模拟交易数据。
数据保存在数据卷 `mysql_data` 中，重启不会丢失，已存在数据不会重复生成。

### Neo4j（只在数据卷为空时导入一次）

`neo4j-init` 检查数据卷：为空且 `/import/neo4j.dump` 存在时自动导入知识图谱；
已有数据则跳过。之后 `init` 容器检查向量/全文索引，缺失时运行
`ecs_demo/addons/create_indexing.py` 补建（会计算 bge 向量，首次较慢）。

dump 数据放在 `docker/neo4j-import/neo4j.dump`，重新导入与导出方法见
`docker/neo4j-import/README.md`。APOC 插件 jar 放在 `docker/neo4j-plugins/`，
容器启动时挂载加载，无需联网下载。

## 常用运维命令

```powershell
docker compose ps                     # 服务状态
docker compose logs -f app            # 应用日志
docker compose logs neo4j-init        # 图谱导入日志
docker compose logs init              # 初始化日志
docker compose restart app            # 重启应用
docker compose stop                   # 停止（保留数据和容器）
docker compose down                   # 停止并删除容器（保留数据卷）
docker compose down -v                # 连数据卷一起删除（彻底重置）

# 进入容器排查
docker compose exec app bash
docker exec -it ecs-mysql mysql -uroot -p    # 密码用 .env 中的 MYSQL_PASSWORD

# 单独重跑初始化（改配置/导入图谱后）
docker compose run --rm init

# 改完代码后重新构建并滚动更新
docker compose up -d --build
```

## 常见问题

1. **拉取镜像失败 / 很慢**：给 Docker Desktop 配置 `registry-mirrors`
   （Docker Desktop → Settings → Docker Engine），或把 `.env` 里的
   `MYSQL_IMAGE` / `NEO4J_IMAGE` 换成能拉到的 tag。
2. **构建 pip 安装慢**：使用上面的 `--build-arg PIP_INDEX_URL=...` 换源。
3. **端口被占用**（3306 / 7474 / 7687 / 5005）：在 `.env` 中改
   `MYSQL_PORT` / `NEO4J_HTTP_PORT` / `NEO4J_BOLT_PORT` / `APP_PORT` 后
   `docker compose up -d`。注意本机已有的 MySQL / Neo4j 服务与容器只能二选一占端口。
4. **知识图谱没数据**：`docker compose logs neo4j-init` 查看导入结果；
   再执行 `docker compose run --rm init` 补建索引。
5. **app 一直不健康**：`docker compose logs app` 查看报错，常见原因是
   `DASHSCOPE_API_KEY` 未配置或 MySQL/Neo4j 未就绪；修复后
   `docker compose restart app`。
6. **想彻底重来**：`docker compose down -v` 清空数据卷后重新
   `docker compose up -d --build`。
7. **日志出现 `apoc.meta.data is unavailable because it is sandboxed`**：
   说明 APOC 沙箱限制未放开，知识库检索会降级为普通闲聊。compose 已通过
   `NEO4J_dbms_security_procedures_unrestricted=apoc.*` 处理；如手工改过配置，
   恢复后执行 `docker compose up -d neo4j && docker compose restart app`
   让检索器重新初始化。
