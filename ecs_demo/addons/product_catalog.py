"""将店铺实时商品目录转换为知识检索结果，只执行固定的参数化查询。"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from wj_ai.retrieval.base_retriever import SearchResult
from wj_ai.shared.config import EndpointsConfig
from wj_ai.shared.llm import create_llm_client
from wj_ai.shared.llm.base_client import LLMClient

logger = logging.getLogger(__name__)


class CatalogQuery(BaseModel):
    intent: Literal["catalog", "graph"]
    keywords: list[str] = Field(default_factory=list, max_length=5)
    category: str | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    in_stock_only: bool = False
    sort: Literal["default", "price_asc", "price_desc"] = "default"


class ProductCatalog:
    PLAN_PROMPT = """你负责将商城知识查询转换为商品目录筛选条件，只返回 JSON，不回答问题、不生成 SQL。
intent 取 catalog 或 graph：
- catalog：本店卖什么、商品列表/分类、有哪些商品、按名称或类别找商品、价格、库存。
- graph：商品规格/功能/属性、品牌知识、售后政策、用户浏览历史等不能仅靠商品目录回答的问题。
“店里有什么商品”“你们卖什么”是 catalog，keywords 为空；不要因为没有具体商品名就拒绝查询。
可以结合最近对话理解“它多少钱”“有没有现货”等追问，但当前消息指定新商品时以新商品为准。
keywords 只填写商品名称、型号或商品 ID 的必要片段，每个词都必须匹配；不要包含“商品、店里、多少钱”等提问用语。
已知分类：{categories}。category 必须取已知分类，或为 null；“数码产品”等表达可映射到已知分类。
字段：intent, keywords（字符串数组）, category, min_price, max_price, in_stock_only, sort。
sort 只能是 default、price_asc、price_desc。未指定的筛选条件留空，不猜测价格、品牌或库存。
示例：{{"intent":"catalog","keywords":[],"category":null}}
示例：{{"intent":"catalog","keywords":["手机"],"max_price":3000}}
"""

    def __init__(self, engine: Engine, llm_client: LLMClient):
        self.engine = engine
        self.llm_client = llm_client

    @classmethod
    def from_project(cls) -> "ProductCatalog":
        project = Path(__file__).resolve().parent.parent
        load_dotenv(project / ".env")
        endpoints = EndpointsConfig.load(project / "endpoints.yml")
        model = endpoints.get_model_config("default")
        if model is None:
            raise ValueError("商品目录查询未配置模型")
        client = create_llm_client(
            type=model.type, model=model.model, api_key=model.api_key,
            api_base=model.api_base, temperature=0.0, max_tokens=256,
            enable_thinking=False,
        )
        # 本 Demo 的商品表与 MySQL Tracker 使用同一业务库，优先使用应用实际配置。
        store = endpoints.tracker_store
        database = {
            "username": store.username, "password": store.password,
            "host": store.host, "port": store.port, "database": store.db,
        } if store.type == "mysql" else {
            "username": os.getenv("MYSQL_USER", "root"), "password": os.getenv("MYSQL_PASSWORD", ""),
            "host": os.getenv("MYSQL_HOST", "localhost"), "port": int(os.getenv("MYSQL_PORT", "3306")),
            "database": os.getenv("MYSQL_DB", "ecs"),
        }
        engine = create_engine(URL.create(
            "mysql+pymysql", **database, query={"charset": "utf8mb4"},
        ), pool_pre_ping=True, connect_args={"connect_timeout": 5, "read_timeout": 10})
        return cls(engine, client)

    def _categories(self) -> list[dict]:
        with self.engine.connect() as connection:
            rows = connection.execute(text(
                "SELECT sku_category AS category, COUNT(*) AS count FROM sku_info "
                "GROUP BY sku_category ORDER BY sku_category"
            ))
            return [dict(row) for row in rows.mappings()]

    def _query(self, plan: CatalogQuery, limit: int) -> tuple[int, list[dict]]:
        clauses = []
        parameters = {"limit": limit}
        if plan.category:
            clauses.append("sku_category = :category")
            parameters["category"] = plan.category
        for index, keyword in enumerate(plan.keywords):
            keyword = keyword.strip()
            if not keyword:
                continue
            key = f"keyword_{index}"
            clauses.append(
                f"(sku_name LIKE :{key} ESCAPE '!' OR sku_category LIKE :{key} ESCAPE '!' "
                f"OR sku_id = :id_{index})"
            )
            literal = keyword.replace("!", "!!").replace("%", "!%").replace("_", "!_")
            parameters[key] = f"%{literal}%"
            parameters[f"id_{index}"] = keyword
        for field, operator in (("min_price", ">="), ("max_price", "<=")):
            value = getattr(plan, field)
            if value is not None:
                clauses.append(f"sku_price {operator} :{field}")
                parameters[field] = value
        if plan.in_stock_only:
            clauses.append("sku_count > 0")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        ordering = {
            "default": "sku_id", "price_asc": "sku_price ASC, sku_id",
            "price_desc": "sku_price DESC, sku_id",
        }[plan.sort]
        with self.engine.connect() as connection:
            total = connection.execute(text("SELECT COUNT(*) FROM sku_info" + where), parameters).scalar_one()
            rows = connection.execute(text(
                "SELECT sku_id, sku_name, sku_category, sku_price, sku_count FROM sku_info"
                + where + " ORDER BY " + ordering + " LIMIT :limit"
            ), parameters)
            return total, [dict(row) for row in rows.mappings()]

    async def search(self, query: str, top_k: int = 5, chat_history: str = "") -> list[SearchResult] | None:
        try:
            categories = await asyncio.to_thread(self._categories)
        except Exception:
            categories = []
        try:
            response = await self.llm_client.complete([
                {"role": "system", "content": self.PLAN_PROMPT.format(
                    categories=json.dumps([row["category"] for row in categories], ensure_ascii=False),
                )},
                {"role": "user", "content": f"最近对话：\n{chat_history}\n\n当前问题：{query}"},
            ])
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            plan = CatalogQuery.model_validate_json(content)
        except Exception as error:
            logger.warning("商品目录查询条件解析失败: %s", type(error).__name__)
            return None
        if plan.intent != "catalog":
            return None
        try:
            total, rows = await asyncio.to_thread(self._query, plan, max(1, min(int(top_k), 10)))
        except Exception as error:
            logger.warning("商品目录读取失败: %s", type(error).__name__)
            return [SearchResult(
                text="当前无法读取店铺商品目录，请稍后重试。", score=1.0,
                metadata={"source": "店铺商品目录", "backend": "mysql.sku_info", "retrieval_error": True},
            )]
        overview = "、".join(f"{row['category']}（{row['count']}款）" for row in categories)
        lines = []
        if overview:
            lines.append(f"本店商品目录共{sum(row['count'] for row in categories)}款商品，分类：{overview}。")
        lines.append(f"按本次查询条件找到{total}款商品，以下展示{len(rows)}款：" if rows else "当前目录中未找到符合本次查询条件的商品。")
        for row in rows:
            lines.append(
                f"商品：{row['sku_name']}；商品编号：{row['sku_id']}；类别：{row['sku_category']}；"
                f"售价：{row['sku_price']:.2f}元；库存：{row['sku_count']}件。"
            )
        if total > len(rows):
            lines.append("以上只是部分商品，可以继续按商品名称或分类查询。")
        logger.info("商品目录查询完成: 匹配%d款，返回%d款", total, len(rows))
        return [SearchResult(text="\n".join(lines), score=1.0, metadata={
            "source": "店铺商品目录", "backend": "mysql.sku_info",
            "total": total, "products": rows, "filters": plan.model_dump(),
        })]

    def close(self) -> None:
        self.engine.dispose()
