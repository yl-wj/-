# syntax=docker/dockerfile:1
# =============================================================================
# LLM 智能客服系统（ecs_demo）—— 应用镜像
#
# 一个镜像同时承载：
#   * 后端：FastAPI 对话服务（REST API + WebSocket，端口 5005）
#   * 前端：/inspect 调试台页面（wj_ai/api/templates/inspect.html，由 FastAPI 直接托管）
#
# 构建： docker compose build
# 运行： docker compose up -d
# =============================================================================
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LANG=C.UTF-8 \
    TZ=Asia/Shanghai

WORKDIR /app

# -----------------------------------------------------------------------------
# 1. Python 依赖（单独分层，代码改动不会触发重新安装）
#    国内网络可在构建时换源：
#      docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# -----------------------------------------------------------------------------
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# 网络抖动时的下载重试参数（国内网络建议配合上面的 PIP_INDEX_URL 换源）
ARG PIP_TIMEOUT=120
ARG PIP_RETRIES=10

COPY requirements-wj.txt ./

# 先装 CPU 版 torch：默认 PyPI 的 Linux 版 torch 会捆绑 CUDA 依赖，镜像体积多 2GB+
RUN pip install --no-cache-dir --timeout "${PIP_TIMEOUT}" --retries "${PIP_RETRIES}" \
        --index-url "${TORCH_INDEX_URL}" "torch>=2.0.0" \
    || pip install --no-cache-dir --timeout "${PIP_TIMEOUT}" --retries "${PIP_RETRIES}" \
        --index-url "${PIP_INDEX_URL}" "torch>=2.0.0"

# cryptography：pymysql 访问 MySQL 8 默认的 caching_sha2_password 认证时需要
RUN pip install --no-cache-dir --timeout "${PIP_TIMEOUT}" --retries "${PIP_RETRIES}" \
    --index-url "${PIP_INDEX_URL}" \
    -r requirements-wj.txt cryptography

# -----------------------------------------------------------------------------
# 2. 项目代码 + 框架本体安装
# -----------------------------------------------------------------------------
COPY . .
RUN pip install --no-cache-dir --no-deps --index-url "${PIP_INDEX_URL}" .

# -----------------------------------------------------------------------------
# 3. 运行环境默认值（docker-compose.yml 会覆盖为容器网络地址）
# -----------------------------------------------------------------------------
ENV MYSQL_HOST=mysql \
    MYSQL_PORT=3306 \
    MYSQL_DB=ecs \
    MYSQL_USER=root \
    REDIS_URL=redis://redis:6379/0 \
    NEO4J_URI=bolt://neo4j:7687 \
    NEO4J_USER=neo4j \
    EMBEDDING_MODEL=/app/ecs_demo/models/bge-base-zh-v1.5

# 运行目录切到项目目录：wj CLI 需要在项目目录下加载 domain/、data/flows/、actions/
WORKDIR /app/ecs_demo

EXPOSE 5005

# 后端 API 与前端调试台（/inspect）同进程启动
CMD ["python", "-m", "wj_ai", "run", "--model", ".", "--host", "0.0.0.0", "--port", "5005"]
