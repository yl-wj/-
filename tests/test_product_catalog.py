"""使用隔离 SQL 数据验证商品目录检索及图服务不可用时的完整回复链路。"""

import json
import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from neo4j.exceptions import ServiceUnavailable
from sqlalchemy import Column, Integer, MetaData, Numeric, String, Table, create_engine
from sqlalchemy.pool import StaticPool

from ecs_demo.addons.information_retrieval import GraphRAG
from ecs_demo.addons.product_catalog import ProductCatalog
from wj_ai.agent.agent import Agent
from wj_ai.core.stores import create_tracker_store
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator
from wj_ai.nlg.response_rephraser import ResponseRephraser
from wj_ai.policies import EnterpriseSearchPolicy, PolicyEnsemble
from wj_ai.retrieval import create_retriever
from wj_ai.shared.llm.base_client import LLMClient, LLMResponse


class ProductCatalogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        self.addCleanup(self.engine.dispose)
        metadata = MetaData()
        self.products = Table(
            "sku_info", metadata,
            Column("sku_id", String, primary_key=True), Column("sku_name", String),
            Column("sku_category", String), Column("sku_price", Numeric(10, 2)),
            Column("sku_count", Integer),
        )
        metadata.create_all(self.engine)
        with self.engine.begin() as connection:
            connection.execute(self.products.insert(), [
                {"sku_id": "sku-1", "sku_name": "智能手机X1", "sku_category": "数码", "sku_price": 2999, "sku_count": 80},
                {"sku_id": "sku-2", "sku_name": "无线蓝牙耳机", "sku_category": "数码", "sku_price": 199, "sku_count": 0},
                {"sku_id": "sku-3", "sku_name": "男士纯棉T恤", "sku_category": "服装", "sku_price": 89.9, "sku_count": 150},
                {"sku_id": "sku-4", "sku_name": "100%纯棉_上衣", "sku_category": "服装", "sku_price": 99, "sku_count": 20},
            ])
        self.planner = AsyncMock(spec=LLMClient)
        self.catalog = ProductCatalog(self.engine, self.planner)
        self.plan()

    def plan(self, **conditions):
        self.planner.complete.return_value = LLMResponse(content=json.dumps({
            "intent": "catalog", **conditions,
        }, ensure_ascii=False))

    def add_furniture(self, count=14):
        rows = [
            {"sku_id": f"furniture-{index:02d}", "sku_name": f"家具款式{index + 1}",
             "sku_category": "家具", "sku_price": 199 + index, "sku_count": index + 1}
            for index in range(count)
        ]
        with self.engine.begin() as connection:
            connection.execute(self.products.insert(), rows)
        return rows

    async def test_store_overview_reads_real_counts_categories_and_bounded_examples(self):
        results = await self.catalog.search("店里有什么商品", top_k=2)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIn("共4款商品", result.text)
        self.assertIn("数码（2款）", result.text)
        self.assertIn("服装（2款）", result.text)
        self.assertIn("部分商品", result.text)
        self.assertIn("售价：2999.00元；库存：80件", result.text)
        self.assertEqual(result.metadata["backend"], "mysql.sku_info")
        self.assertEqual(result.metadata["total"], 4)
        self.assertEqual(len(result.metadata["products"]), 2)

    async def test_name_category_budget_and_stock_filters_use_database_values(self):
        self.plan(category="数码", max_price=200, in_stock_only=True)
        result = (await self.catalog.search("200元以内有现货的数码商品"))[0]
        self.assertEqual(result.metadata["total"], 0)
        self.assertEqual(result.metadata["products"], [])
        self.assertIn("未找到符合", result.text)

        self.plan(keywords=["耳机"], category="数码", max_price=200)
        result = (await self.catalog.search("耳机多少钱，有库存吗"))[0]
        self.assertEqual([row["sku_id"] for row in result.metadata["products"]], ["sku-2"])
        self.assertIn("库存：0件", result.text)

    async def test_prices_and_stock_are_refreshed_for_repeated_questions(self):
        self.plan(keywords=["智能手机X1"])
        await self.catalog.search("智能手机X1多少钱")
        with self.engine.begin() as connection:
            connection.execute(self.products.update().where(self.products.c.sku_id == "sku-1").values(sku_price=2799, sku_count=7))
        result = (await self.catalog.search("智能手机X1多少钱"))[0]
        self.assertIn("售价：2799.00元；库存：7件", result.text)
        self.assertNotIn("2999.00", result.text)

    async def test_wildcards_and_sql_fragments_are_literal_product_names(self):
        for keyword, expected in (("100%纯棉_", 1), ("%' OR 1=1 --", 0)):
            with self.subTest(keyword=keyword):
                self.plan(keywords=[keyword])
                result = (await self.catalog.search(keyword))[0]
                self.assertEqual(result.metadata["total"], expected)
        self.plan()
        self.assertEqual((await self.catalog.search("所有商品"))[0].metadata["total"], 4)

    async def test_sort_and_limit_are_enforced(self):
        self.plan(sort="price_asc", min_price=90)
        result = (await self.catalog.search("按价格从低到高看90元以上的商品", top_k=1))[0]
        self.assertEqual(result.metadata["products"][0]["sku_id"], "sku-4")
        self.assertEqual(result.metadata["total"], 3)

    async def test_all_category_styles_are_returned_beyond_default_and_old_cap(self):
        furniture = self.add_furniture()
        self.plan(category="家具", list_all=True)
        result = (await self.catalog.search("家具类商品所有款式", top_k=3))[0]
        self.assertEqual(result.metadata["total"], 14)
        self.assertEqual(
            [row["sku_id"] for row in result.metadata["products"]],
            [row["sku_id"] for row in furniture],
        )
        answer = result.metadata["catalog_response"]
        self.assertIn("家具类商品共14款，全部如下", answer)
        self.assertEqual(len(re.findall(r"(?m)^\d+\. ", answer)), 14)
        for row in furniture:
            self.assertIn(row["sku_id"], answer)

    async def test_requested_count_overrides_retrieval_default(self):
        self.plan(limit=4)
        result = (await self.catalog.search("列出4款商品", top_k=1))[0]
        self.assertEqual(len(result.metadata["products"]), 4)
        self.assertEqual(len(re.findall(r"(?m)^\d+\. ", result.metadata["catalog_response"])), 4)

    async def test_all_styles_overrides_an_accidental_sample_count(self):
        self.add_furniture()
        self.plan(category="家具", list_all=True, limit=3)
        result = (await self.catalog.search("不要只给三款，家具全部列出", top_k=3))[0]
        self.assertEqual(len(result.metadata["products"]), 14)

    async def test_requested_count_above_available_returns_truthful_total(self):
        self.plan(limit=20)
        result = (await self.catalog.search("给我20款商品", top_k=3))[0]
        self.assertEqual(result.metadata["total"], 4)
        self.assertEqual(len(result.metadata["products"]), 4)
        self.assertIn("共4款，全部如下", result.metadata["catalog_response"])

    async def test_full_list_with_no_matches_does_not_invent_styles(self):
        self.plan(keywords=["不存在的商品"], list_all=True)
        result = (await self.catalog.search("列出该商品所有款式"))[0]
        self.assertEqual(result.metadata["products"], [])
        self.assertIn("未找到符合", result.metadata["catalog_response"])

    async def test_specs_and_private_history_are_left_for_graph_search(self):
        self.plan(intent="graph")
        with patch.object(self.catalog, "_query", wraps=self.catalog._query) as query:
            self.assertIsNone(await self.catalog.search("我浏览过哪些商品"))
        query.assert_not_called()

    async def test_followup_history_reaches_query_planner(self):
        self.plan(keywords=["智能手机X1"])
        await self.catalog.search("它多少钱", chat_history="user:想了解智能手机X1\nbot:需要查看价格吗？")
        request = self.planner.complete.call_args.args[0]
        self.assertIn("智能手机X1", request[1]["content"])
        self.assertIn("当前问题：它多少钱", request[1]["content"])

    def test_catalog_uses_application_database_instead_of_stale_docker_port(self):
        endpoints = SimpleNamespace(
            tracker_store=SimpleNamespace(
                type="mysql", host="localhost", port=3306, db="ecs", username="root", password="test:p@ss",
            ),
            get_model_config=lambda name: SimpleNamespace(
                type="qwen", model="test-model", api_key="test-key", api_base=None,
            ),
        )
        with patch.dict(os.environ, {"MYSQL_PORT": "13306"}):
            with patch("ecs_demo.addons.product_catalog.EndpointsConfig.load", return_value=endpoints):
                with patch("ecs_demo.addons.product_catalog.create_llm_client", return_value=self.planner):
                    with patch("ecs_demo.addons.product_catalog.create_engine", return_value=self.engine) as factory:
                        ProductCatalog.from_project()
        url = factory.call_args.args[0]
        self.assertEqual(url.port, 3306)
        self.assertEqual(url.database, "ecs")
        self.assertEqual(url.password, "test:p@ss")

    async def test_database_failure_returns_explicit_unavailability(self):
        self.products.drop(self.engine)
        with self.assertLogs("ecs_demo.addons.product_catalog", level="WARNING"):
            result = (await self.catalog.search("店里有什么商品"))[0]
        self.assertTrue(result.metadata["retrieval_error"])
        self.assertIn("当前无法读取", result.text)

    async def test_graph_connection_failure_keeps_catalog_retriever_available(self):
        with patch("ecs_demo.addons.information_retrieval.ProductCatalog.from_project", return_value=self.catalog):
            with patch.object(GraphRAG, "_connect_graph", side_effect=ServiceUnavailable("test offline")):
                with self.assertLogs("retrieval", level="WARNING"):
                    retriever = create_retriever("ecs_demo.addons.information_retrieval.GraphRAG", {"uri": "bolt://offline"})
        self.addCleanup(retriever.close)
        self.assertFalse(retriever._graph_available)
        retriever.route_label = AsyncMock()
        results = await retriever.search("店里有什么商品")
        self.assertEqual(results[0].metadata["total"], 4)
        retriever.route_label.assert_not_awaited()

    async def test_graph_questions_still_execute_cypher(self):
        self.plan(intent="graph")
        retriever = GraphRAG()
        retriever._catalog = self.catalog
        retriever.route_label = AsyncMock(return_value=[])
        retriever.node_retrieval = AsyncMock(return_value={})
        retriever.generate_cypher = AsyncMock(return_value="MATCH (s:SKU) RETURN s.sku_desc LIMIT 1")
        retriever.cypher_corrector = lambda query: query
        retriever.validate_cypher = AsyncMock(return_value=[])
        retriever.driver = MagicMock()
        retriever.driver.execute_query.return_value = SimpleNamespace(records=[{"sku_desc": "支持无线充电"}])
        results = await retriever.search("这个手机支持什么功能")
        self.assertEqual(results[0].metadata["backend"], "neo4j")
        retriever.driver.execute_query.assert_called_once()

    async def test_unavailable_graph_returns_evidence_instead_of_empty_chitchat_fallback(self):
        self.plan(intent="graph")
        retriever = GraphRAG()
        retriever._catalog = self.catalog
        retriever._graph_config = {"uri": "bolt://offline"}
        with patch.object(retriever, "_connect_graph", side_effect=ServiceUnavailable("test offline")):
            with self.assertLogs("retrieval", level="WARNING"):
                result = (await retriever.search("手机支持哪些功能"))[0]
        self.assertTrue(result.metadata["retrieval_error"])
        self.assertIn("当前知识查询服务暂不可用", result.text)

    async def test_agent_retrieves_store_catalog_and_does_not_rewrite_grounded_answer(self):
        retriever = GraphRAG()
        retriever._catalog = self.catalog
        command_client = AsyncMock(spec=LLMClient)
        command_client.complete.return_value = LLMResponse(content="knowledge_answer")
        reply_client = AsyncMock(spec=LLMClient)
        reply_client.complete.return_value = LLMResponse(content="本店有数码和服装商品，包括智能手机X1，售价2999.00元。")
        agent = Agent(
            tracker_store=create_tracker_store("memory"),
            command_generator=LLMCommandGenerator(llm_client=command_client),
            policy_ensemble=PolicyEnsemble([EnterpriseSearchPolicy(llm_client=reply_client, retriever=retriever)]),
            nlg_generator=ResponseRephraser(llm_client=reply_client),
        )
        self.addAsyncCleanup(agent.close)
        response = await agent.handle_message("店里有什么商品")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(len(response.messages), 1)
        self.assertIn("智能手机X1", response.messages[0]["text"])
        self.assertFalse(response.messages[0]["metadata"]["rephrase"])
        reply_client.complete.assert_awaited_once()
        context = reply_client.complete.call_args.args[0][0]["content"]
        self.assertIn("共4款商品", context)
        self.assertIn("售价：2999.00元", context)

    async def test_agent_delivers_all_fourteen_styles_without_model_summarization(self):
        furniture = self.add_furniture()
        self.plan(category="家具", list_all=True)
        retriever = GraphRAG()
        retriever._catalog = self.catalog
        command_client = AsyncMock(spec=LLMClient)
        command_client.complete.return_value = LLMResponse(content="knowledge_answer")
        reply_client = AsyncMock(spec=LLMClient)
        reply_client.complete.return_value = LLMResponse(content="错误地只展示三款")
        agent = Agent(
            tracker_store=create_tracker_store("memory"),
            command_generator=LLMCommandGenerator(llm_client=command_client),
            policy_ensemble=PolicyEnsemble([EnterpriseSearchPolicy(llm_client=reply_client, retriever=retriever)]),
            nlg_generator=ResponseRephraser(llm_client=reply_client),
        )
        self.addAsyncCleanup(agent.close)
        response = await agent.handle_message("家具类商品所有款式")
        self.assertIsNone(response.metadata["error"])
        self.assertEqual(len(response.messages), 1)
        answer = response.messages[0]["text"]
        self.assertEqual(len(re.findall(r"(?m)^\d+\. ", answer)), 14)
        for row in furniture:
            self.assertIn(row["sku_id"], answer)
        self.assertFalse(response.messages[0]["metadata"]["rephrase"])
        reply_client.complete.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
