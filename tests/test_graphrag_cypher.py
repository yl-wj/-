"""用实际清洗、关系校正和查询流程复现Cypher故障；不访问外部模型或业务数据库。"""
from types import SimpleNamespace
import logging
import unittest
from unittest.mock import AsyncMock, MagicMock

from langchain_community.chains.graph_qa.cypher import CypherQueryCorrector, Schema
from neo4j.exceptions import CypherSyntaxError

from ecs_demo.addons.information_retrieval import GraphRAG, RouteItem, get_chat_history
from wj_ai.core.tracker import BotMessage, DialogueStateTracker, UserMessage


PUBLIC = "MATCH (s:SKU) RETURN s.sku_name AS sku_name LIMIT 5"
PRIVATE = "MATCH (u:User)-[:View]->(s:SKU) WHERE toString(u.user_id) = $user_id RETURN s.sku_name AS sku_name LIMIT 5"
WRONG_PATH = "MATCH (u:User)-[:View]->(s:SPU) WHERE toString(u.user_id) = $user_id RETURN s.spu_name"


class CypherOutputTests(unittest.TestCase):
    def test_cleaning_handles_paired_and_dangling_fences(self):
        for content in [
            PUBLIC, PUBLIC + "\n```", "```cypher\n" + PUBLIC,
            "```cypher\n" + PUBLIC + "\n```",
            "说明：\n```CYPHER\r\n" + PUBLIC + "\r\n```\n以上为查询。",
            "````cypher\n" + PUBLIC + "\n````",
            "~~~cypher\n" + PUBLIC + "\n~~~",
            "<think>分析查询</think>\n```cypher\n" + PUBLIC + "\n```",
            [{"type": "text", "text": "```cypher\n" + PUBLIC + "\n```"}],
        ]:
            with self.subTest(content=content):
                self.assertEqual(GraphRAG._clean_cypher(content), PUBLIC)

    def test_cleaning_does_not_modify_identifiers_or_quoted_backticks(self):
        cypher = "MATCH (s:`SKU`) RETURN s.`商品 名称`, '```a```' AS literal"
        self.assertEqual(GraphRAG._clean_cypher(cypher), cypher)

    def test_empty_outputs_stay_empty(self):
        for content in (None, "", "  ", "```cypher\n```", "<think>没有输出</think>"):
            with self.subTest(content=content):
                self.assertEqual(GraphRAG._clean_cypher(content), "")

    def test_validation_reads_fenced_json_and_never_treats_bad_output_as_success(self):
        self.assertEqual(GraphRAG._validation_errors("<think>检查</think>```json\n[]\n```"), [])
        self.assertEqual(GraphRAG._validation_errors('["缺少用户范围"]'), ["缺少用户范围"])
        for content in ("", "没有问题", '{"errors": []}', "[123]", "[null]"):
            with self.subTest(content=content):
                self.assertTrue(GraphRAG._validation_errors(content))

    def test_real_tracker_state_preserves_user_id_and_chat_history(self):
        tracker = DialogueStateTracker(sender_id="graph-test")
        tracker.set_slot("user_id", "1001")
        tracker.update_with_message(UserMessage(text="有哪些手机品牌"))
        tracker.add_bot_message(BotMessage(text="需要查看具体机型吗？"))
        tracker.update_with_message(UserMessage(text="需要"))
        state = tracker.to_dict()
        rag = GraphRAG()
        self.assertEqual(rag._extract_user_prefilter(state), {"user_id": "1001"})
        self.assertEqual(get_chat_history(state, "1001"), "user_id=1001:有哪些手机品牌\nbot:需要查看具体机型吗？\nuser_id=1001:需要")
        self.assertEqual(rag._extract_user_prefilter({"slots": {"user_id": "1001"}}), {"user_id": "1001"})
        self.assertEqual(rag._extract_user_prefilter({"slots": {"user_id": {"value": None}}}), {})

    def test_legacy_event_history_remains_supported_and_bounded(self):
        state = {"events": [{"event": "user", "text": str(index)} for index in range(8)]}
        history = get_chat_history(state, "1001")
        self.assertEqual(history.splitlines(), [f"user_id=1001:{index}" for index in range(3, 8)])


class CypherSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        logger = logging.getLogger("retrieval")
        original_level = logger.level
        logger.setLevel(logging.WARNING)
        self.addCleanup(logger.setLevel, original_level)
        self.rag = GraphRAG()
        self.rag.neo4j_schema = "(:User {user_id: INTEGER})-[:View]->(:SKU {sku_name: STRING})"
        self.rag.cypher_corrector = CypherQueryCorrector([Schema("User", "View", "SKU")])
        self.rag.route_label = AsyncMock(return_value=[RouteItem(label="SKU", entity="手机")])
        self.rag.node_retrieval = AsyncMock(return_value={"SKU": [{"sku_name": "测试手机"}]})
        self.rag.llm = SimpleNamespace(ainvoke=AsyncMock())
        self.executed = []
        self.syntax_failures = set()
        self.unknown_properties = set()

        def execute(cypher, parameters=None):
            if cypher.startswith("EXPLAIN "):
                body = cypher[len("EXPLAIN "):]
                if body in self.syntax_failures:
                    raise CypherSyntaxError("Invalid Cypher syntax")
                query_type = "rw" if "DELETE" in body else "r"
                statuses = [SimpleNamespace(raw_classification="UNRECOGNIZED", status_description="Unknown property: View")] if body in self.unknown_properties else []
                return SimpleNamespace(summary=SimpleNamespace(query_type=query_type, gql_status_objects=statuses))
            self.executed.append((cypher, parameters))
            return SimpleNamespace(records=[{"sku_name": "测试手机", "user_id": "1001"}])

        self.rag.driver = MagicMock()
        self.rag.driver.execute_query.side_effect = execute
        self.state = {"slots": {"user_id": "1001"}}

    def answers(self, *contents):
        self.rag.llm.ainvoke.side_effect = [SimpleNamespace(content=content) for content in contents]

    async def test_public_search_cleans_fences_and_runs_without_user_path(self):
        self.answers(PUBLIC + "\n```", "[]")
        results = await self.rag.search("有哪些手机品牌", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual(self.executed[0][0], PUBLIC)
        self.assertIn("公共商品、品牌、分类、属性查询不必包含 User", self.rag.llm.ainvoke.call_args_list[1].args[0].to_string())
        self.rag.route_label.assert_awaited_once_with("有哪些手机品牌")

    async def test_empty_model_outputs_stop_after_bounded_repairs_without_any_db_query(self):
        self.answers("", "```cypher\n```", "")
        with self.assertLogs("retrieval", level="WARNING") as logs:
            results = await self.rag.search("查手机", tracker_state=self.state)
        self.assertEqual(results, [])
        self.rag.driver.execute_query.assert_not_called()
        self.assertEqual(self.rag.llm.ainvoke.await_count, 3)
        self.assertIn("终止本次检索", "".join(logs.output))
        self.assertEqual(self.rag.search_cache_info()["size"], 0)

    async def test_private_search_is_revalidated_after_model_correction(self):
        self.answers(PUBLIC, '["未按当前用户过滤浏览记录"]', PRIVATE + "\n```", "[]")
        results = await self.rag.search("我浏览过哪些手机", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual([query for query, _ in self.executed], [PRIVATE])
        plans = [call.args[0] for call in self.rag.driver.execute_query.call_args_list if call.args[0].startswith("EXPLAIN ")]
        self.assertEqual(plans, ["EXPLAIN " + PUBLIC, "EXPLAIN " + PRIVATE])
        self.assertEqual(self.executed[0][1]["user_id"], "1001")

    async def test_schema_rejection_is_repaired_instead_of_executing_empty_query(self):
        self.answers(WRONG_PATH, PRIVATE, "[]")
        results = await self.rag.search("我浏览过哪些商品", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual(self.executed[0][0], PRIVATE)
        correction_prompt = self.rag.llm.ainvoke.call_args_list[1].args[0].to_string()
        self.assertIn("关系校正器拒绝了查询", correction_prompt)
        self.assertIn(WRONG_PATH, correction_prompt)

    async def test_repeated_invalid_schema_never_executes_or_validates_an_empty_string(self):
        self.answers(WRONG_PATH, WRONG_PATH, WRONG_PATH)
        with self.assertLogs("retrieval", level="WARNING"):
            self.assertEqual(await self.rag.search("浏览记录", tracker_state=self.state), [])
        self.rag.driver.execute_query.assert_not_called()

    async def test_empty_correction_can_be_repaired_without_falling_back_to_invalid_original(self):
        self.answers(PUBLIC, '["缺少用户范围"]', "", PRIVATE, "[]")
        results = await self.rag.search("我浏览过哪些商品", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual([query for query, _ in self.executed], [PRIVATE])

    async def test_persistently_invalid_corrected_query_is_not_executed(self):
        self.answers(PUBLIC, '["缺少用户范围"]', PUBLIC, '["仍然缺少用户范围"]', PUBLIC, '["仍然缺少用户范围"]')
        with self.assertLogs("retrieval", level="WARNING"):
            results = await self.rag.search("我浏览过哪些商品", tracker_state=self.state)
        self.assertEqual(results, [])
        self.assertEqual(self.executed, [])

    async def test_syntax_failure_is_repaired_and_checked_again(self):
        broken = "MATCH (s:SKU) RETURN"
        self.syntax_failures.add(broken)
        self.answers(broken, PUBLIC, "[]")
        results = await self.rag.search("查询手机", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual(self.executed[0][0], PUBLIC)

    async def test_validation_and_execution_bind_the_same_query_and_user_parameters(self):
        query = "CALL db.index.fulltext.queryNodes('sku_fulltext', $query) YIELD node RETURN node.sku_name"
        self.answers(query, "[]")
        await self.rag.search("华为手机", tracker_state=self.state)
        calls = self.rag.driver.execute_query.call_args_list
        self.assertEqual(calls[0].args[1], {"query": "华为手机", "user_id": "1001"})
        self.assertEqual(calls[-1].args[1], calls[0].args[1])

    async def test_unknown_property_warning_triggers_repair_before_execution(self):
        broken = PRIVATE + " ORDER BY u.View.view_time DESC"
        self.unknown_properties.add(broken)
        self.answers(broken, PRIVATE, "[]")
        results = await self.rag.search("我最近浏览过的商品", tracker_state=self.state)
        self.assertEqual(len(results), 1)
        self.assertEqual([query for query, _ in self.executed], [PRIVATE])
        self.assertIn("Unknown property", self.rag.llm.ainvoke.call_args_list[1].args[0].to_string())

    async def test_invalid_validator_json_does_not_silently_pass(self):
        self.answers(PUBLIC, "这个查询没有问题", PUBLIC, "```json\n[]\n```")
        await self.rag.search("查询手机", tracker_state=self.state)
        self.assertEqual(self.rag.llm.ainvoke.await_count, 4)
        self.assertEqual(len(self.executed), 1)

    async def test_writing_query_is_only_explained_and_never_executed(self):
        writing = "MATCH (s:SKU) DELETE s"
        self.answers(writing, writing, writing)
        with self.assertLogs("retrieval", level="WARNING"):
            results = await self.rag.search("查询商品", tracker_state=self.state)
        self.assertEqual(results, [])
        self.assertEqual(self.executed, [])

    async def test_user_node_lookup_accepts_text_ids(self):
        # 不再调用mock，直接检查实际入口检索如何绑定用户ID。
        await GraphRAG.node_retrieval(self.rag, [RouteItem(label="User", entity="member-1001")], 5)
        cypher, parameters = self.rag.driver.execute_query.call_args.args
        self.assertIn("toString(u.user_id)", cypher)
        self.assertEqual(parameters, {"user_id": "member-1001"})

    async def test_cache_keeps_different_users_separate(self):
        self.answers(PUBLIC, "[]", PUBLIC, "[]")
        await self.rag.search("查手机", tracker_state=self.state)
        await self.rag.search("查手机", tracker_state=self.state)
        self.assertEqual(len(self.executed), 1)
        await self.rag.search("查手机", tracker_state={"slots": {"user_id": "1002"}})
        self.assertEqual(len(self.executed), 2)
        self.assertEqual(self.executed[-1][1]["user_id"], "1002")

    async def test_followup_history_reaches_generation_and_validation(self):
        tracker = DialogueStateTracker(sender_id="graph-followup")
        tracker.set_slot("user_id", "1001")
        tracker.update_with_message(UserMessage(text="我浏览过哪些手机"))
        tracker.add_bot_message(BotMessage(text="需要查看具体机型吗？"))
        tracker.update_with_message(UserMessage(text="需要"))
        self.answers(PRIVATE, "[]")
        await self.rag.search("需要", tracker_state=tracker.to_dict())
        self.assertEqual(self.executed[0][1]["user_id"], "1001")
        self.assertEqual(self.executed[0][1]["query"], "需要")
        for call in self.rag.llm.ainvoke.call_args_list:
            prompt = call.args[0].to_string()
            self.assertIn("我浏览过哪些手机", prompt)
            self.assertIn("需要查看具体机型吗？", prompt)


if __name__ == "__main__":
    unittest.main()
