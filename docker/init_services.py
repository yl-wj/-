# -*- coding: utf-8 -*-
"""
容器一次性初始化脚本（由 docker-compose 的 init 服务执行）。

职责：
  1. 等待 MySQL / Neo4j 就绪（compose 健康检查之外的兜底重试）
  2. MySQL：建库 + 建表 + 写入基础字典数据（幂等，可重复执行）
  3. MySQL：订单数据为空时生成模拟交易数据（gen_data.py）
  4. Neo4j：图谱已有节点但缺少向量/全文索引时，创建索引并计算 embedding

说明：
  - Neo4j 知识图谱数据由 compose 的 neo4j-init 服务通过 neo4j.dump 导入，
    本脚本只负责在其之后补建向量/全文索引。
  - 可选步骤（造数、图谱索引）失败只告警不中断，保证 app 服务能正常启动。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent / "ecs_demo"

NEO4J_LABELS = ["Category1", "Category2", "Category3", "Trademark", "SPU", "SKU", "Attr"]


def log(message: str, level: str = "INFO") -> None:
    print(f"[init][{level}] {message}", flush=True)


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise SystemExit(f"[init] 缺少环境变量: {name}")
    return value


def mysql_params() -> dict:
    return {
        "host": env("MYSQL_HOST", "mysql"),
        "port": int(env("MYSQL_PORT", "3306")),
        "user": env("MYSQL_USER", "root"),
        "password": env("MYSQL_PASSWORD", ""),
    }


def mysql_url() -> str:
    params = mysql_params()
    db_name = env("MYSQL_DB", "ecs")
    return (
        f"mysql+pymysql://{params['user']}:{params['password']}"
        f"@{params['host']}:{params['port']}/{db_name}?charset=utf8"
    )


def wait_for_mysql(timeout: int = 180) -> None:
    import pymysql

    params = mysql_params()
    deadline = time.monotonic() + timeout
    while True:
        try:
            conn = pymysql.connect(
                host=params["host"],
                port=params["port"],
                user=params["user"],
                password=params["password"],
                charset="utf8mb4",
                connect_timeout=5,
            )
            conn.close()
            log(f"MySQL 已就绪: {params['host']}:{params['port']}")
            return
        except Exception as exc:  # noqa: BLE001
            if time.monotonic() >= deadline:
                raise SystemExit(f"[init] 等待 MySQL 超时: {exc}") from exc
            log(f"等待 MySQL 就绪... ({exc})")
            time.sleep(3)


def wait_for_neo4j(timeout: int = 180) -> None:
    from neo4j import GraphDatabase

    uri = env("NEO4J_URI", "bolt://neo4j:7687")
    auth = (env("NEO4J_USER", "neo4j"), env("NEO4J_PASSWORD", ""))
    deadline = time.monotonic() + timeout
    while True:
        driver = GraphDatabase.driver(uri, auth=auth)
        try:
            driver.verify_connectivity()
            log(f"Neo4j 已就绪: {uri}")
            return
        except Exception as exc:  # noqa: BLE001
            if time.monotonic() >= deadline:
                raise SystemExit(f"[init] 等待 Neo4j 超时: {exc}") from exc
            log(f"等待 Neo4j 就绪... ({exc})")
            time.sleep(3)
        finally:
            driver.close()


def run_script(script: str, fatal: bool = False) -> bool:
    if not (PROJECT_DIR / script).exists():
        message = f"脚本不存在: {script}"
        if fatal:
            raise SystemExit(f"[init] {message}")
        log(message, level="WARN")
        return False
    log(f"执行 {script} ...")
    result = subprocess.run(
        [sys.executable, script],
        cwd=PROJECT_DIR,
        check=False,
    )
    if result.returncode != 0:
        message = f"{script} 执行失败（exit={result.returncode}）"
        if fatal:
            raise SystemExit(f"[init] {message}")
        log(f"{message}，继续执行后续步骤", level="WARN")
        return False
    log(f"{script} 执行完成")
    return True


def ensure_mysql_data() -> None:
    # 1) 建库建表 + 基础字典数据（幂等）
    run_script("init_db.py", fatal=True)

    # 2) 模拟交易数据：仅在订单表为空时生成
    from sqlalchemy import create_engine, text

    engine = create_engine(mysql_url())
    try:
        with engine.connect() as conn:
            order_count = conn.execute(text("SELECT COUNT(*) FROM order_info")).scalar_one()
    finally:
        engine.dispose()

    if order_count == 0:
        run_script("gen_data.py")
    else:
        log(f"订单数据已存在（{order_count} 条），跳过 gen_data.py")


def ensure_neo4j_indexes() -> None:
    from neo4j import GraphDatabase

    uri = env("NEO4J_URI", "bolt://neo4j:7687")
    auth = (env("NEO4J_USER", "neo4j"), env("NEO4J_PASSWORD", ""))
    driver = GraphDatabase.driver(uri, auth=auth)
    try:
        node_count = driver.execute_query("MATCH (n) RETURN count(n) AS c").records[0]["c"]
        if node_count == 0:
            log(
                "Neo4j 图谱为空：跳过索引创建。"
                "可运行 `docker compose logs neo4j-init` 检查 neo4j.dump 导入情况",
                level="WARN",
            )
            return

        existing = {record["name"] for record in driver.execute_query("SHOW INDEXES").records}
        needed = {
            f"{label.lower()}_{suffix}"
            for label in NEO4J_LABELS
            for suffix in ("vector", "fulltext")
        }
        missing = sorted(needed - existing)
        if not missing:
            log(f"Neo4j 图谱 {node_count} 个节点，向量/全文索引已存在，跳过创建")
            return

        log(f"Neo4j 图谱 {node_count} 个节点，缺少索引 {missing}，开始创建（首次较慢）…")
        run_script("addons/create_indexing.py")
    finally:
        driver.close()


def main() -> None:
    log(f"初始化开始，项目目录: {PROJECT_DIR}")
    if not PROJECT_DIR.exists():
        raise SystemExit(f"[init] 项目目录不存在: {PROJECT_DIR}")

    wait_for_mysql()
    wait_for_neo4j()
    ensure_mysql_data()
    ensure_neo4j_indexes()
    log("初始化完成")


if __name__ == "__main__":
    main()
