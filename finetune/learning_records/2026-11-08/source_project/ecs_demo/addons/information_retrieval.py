"""
实现思路：
    先确定查询知识图谱的入口节点，根据入口节点和用户意图生成Cypher语句进行查询
    1.LLM根据用户输入，确定需要的入口节点类型以及实体
    2.根据提供的入口节点类型和实体，使用混合检索获取候选入口节点信息
    3.LLM根据用户输入和入口节点信息生成Cypher查询语句
    4.LLM验证生成的Cypher语法、逻辑是否正确，罗列出错误信息
    5.LLM根据用户输入、入口节点、错误信息、先前Cypher语句来生成更正后的Cypher语句
    6.执行Cypher查询，返回查询结果
工作流程:
    用户提问：用户输入查询问题
    标签路由：LLM识别问题涉及的节点类型和实体
    节点检索：使用混合检索找到候选入口节点
    Cypher生成：LLM根据入口节点和问题生成Cypher查询语句
    语句验证：验证Cypher语句的正确性
    语句校正：如有错误则进行校正
    执行查询：在Neo4j中执行Cypher查询
    返回结果：将查询结果返回给用户
"""
#http://localhost:7474/browser/preview/
#neo4j本地地址
import os
import re
import json
import dotenv
import jieba
import logging
import asyncio
import time
from typing import Any, Text, Dict, List, Optional
from cachetools import TTLCache  # type: ignore[import-untyped]
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from neo4j.exceptions import Neo4jError
from neo4j_graphrag.retrievers import HybridRetriever
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.graphs.neo4j_graph import Neo4jGraph
from langchain_community.chains.graph_qa.cypher import CypherQueryCorrector, Schema
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

# 导入 wj_ai 基类
from wj_ai.retrieval.base_retriever import InformationRetrieval, SearchResult
if __package__:
    from .product_catalog import ProductCatalog
else:
    from product_catalog import ProductCatalog

# 配置控制台日志
logger = logging.getLogger("retrieval")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter("[%(levelname)s]%(asctime)s: %(message)s")
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# 路由输出定义,使用Pydantic定义数据模型
class RouteItem(BaseModel):
    label: str = Field(..., description='节点类型，比如"SKU"')
    entity: str = Field(..., description="实体文本")


class RouteOutput(BaseModel):
    outputs: list[RouteItem]


def get_chat_history(tracker_state: dict[str, Any], user_id) -> str:
    """从 tracker state 中提取聊天历史"""
    chat_history: List[str] = []
    events = tracker_state.get("events") if tracker_state else None
    # 框架持久化格式使用 dialogue_turns；同时兼容旧版扁平 events。
    if tracker_state and not events:
        events = []
        for turn in tracker_state.get("dialogue_turns", []):
            if turn.get("user_message"):
                events.append({"event": "user", "text": turn["user_message"].get("text")})
            events.extend(
                {"event": "bot", "text": message.get("text")}
                for message in turn.get("bot_messages", [])
            )
        if not events and tracker_state.get("latest_message"):
            events.append({"event": "user", "text": tracker_state["latest_message"].get("text")})
    if not events:
        return ""
    for event in events:
        text = (event.get("text") or "").strip()
        if not text:
            continue
        if event.get("event") == "user":
            role = f"user_id={user_id}" if user_id else "user"
            chat_history.append(f"{role}:{text}")
        elif event.get("event") == "bot":
            chat_history.append(f"bot:{text}")

    # 返回最近5条聊天记录，用换行符连接成一个字符串。（奇数条，最后一条为用户最后的提问，前面是成对的问答）
    return "\n".join(chat_history[-5:])


class GraphRAG(InformationRetrieval):
    """继承了 InformationRetrieval 基类"""

    MAX_CYPHER_CORRECTIONS = 2
    CYPHER_RULES = (
        "只生成只读查询。可用参数为 $query（当前提问文本）和 $user_id（当前用户ID字符串），"
        "不要使用未提供的参数。\n"
        "公共商品、品牌、分类、属性查询不必包含 User、$user_id 或 View；"
        "不能仅因上下文提供了user_id，就强制公共查询使用用户关系。\n"
        "涉及当前用户浏览记录、购买记录、订单、售后、物流、收货信息等私有数据时，"
        "必须通过schema中实际存在的用户关系限定当前用户，使用 $user_id，"
        "并以 toString(u.user_id) = $user_id 兼容字符串或整数类型的用户ID。"
        "没有当前用户ID时不得查询用户私有数据。\n"
        "只有查询用户浏览行为时才要求对应的 View 关系，不能把浏览关系强加给普通商品查询。"
        "节点标签、关系类型和方向必须以schema为准，不要编造不存在的关系。\n"
        "属性也必须在schema中存在。关系属性必须通过关系变量访问，例如先匹配 [v:View]，"
        "再使用schema声明的 v.view_time；不能使用 u.View.view_time 或把关系属性当成节点属性。"
        "如果schema没有时间字段，不要编造排序字段，也不要要求补充不存在的时间属性。\n"
    )

    USER_SCOPE_SLOT_KEYS = (
        "user_id",
        "member_level",
        "region",
        "city",
        "preferred_brand",
    )

    def __init__(
        self,
        embeddings=None,
        search_cache_maxsize: int = 1000,
        search_cache_ttl: int = 300,
    ):
        super().__init__(embeddings)
        self.driver = None
        self._catalog = None
        self._graph_config = None
        self._graph_available = False
        self._graph_last_attempt = 0.0
        self._search_cache = TTLCache(
            maxsize=max(search_cache_maxsize, 1),
            ttl=max(search_cache_ttl, 1),
        )
        # 入口节点可选标签
        self.optional_label = (
            '- Category1:   一级分类，如"食品饮料"、"家用电器"、"手机"'
            '- Category2:   二级分类，如"大家电"、"香水彩妆"'
            '- Category3:   三级分类，如"手机"、"香水"、"笔记本"'
            '- Trademark:   品牌，如"华为"、"索芙特"、"金沙河"'
            '- SPU:         商品名称，如"华为Mate 40 pro"'
            '- SKU:         单品名称，如"联想(Lenovo) 拯救者Y9000P 2022 16英寸游戏笔记本电脑 i9-12900H RTX3070Ti 钛晶灰"'
            '- Attr:        商品属性值，如"70英寸"、"蓝色"、"非有机食品"'
            '- User:        用户ID，如"176"'
        )
        # 节点标签路由 prompt
        # PromptTemplate是基础的提示模板类，用于传统的文本生成场景：
        # ChatPromptTemplate是专为聊天模型设计的提示模板类（系统消息、用户消息、AI消息等，适合多轮对话）
        self.route_label_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "你是一个智能检索路由Agent。"
                    "现在根据用户输入判断最可能需要的一个或多个标签以及每个标签对应的实体，作为后续Neo4j查询的入口节点\n"
                    "**注意：如果查询与用户相关，需要将用户信息加入入口节点**\n"
                    '以严格JSON格式输出结果，比如"[{{"label": "SPU", "entity": "iPhone 16 Pro"}}]"。'
                    "可选节点类型:\n{optional_label}"
                ),
                HumanMessagePromptTemplate.from_template("{query}"),
            ]
        )
        # Cypher 生成 prompt
        self.generate_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "你是一个Cypher专家，正在根据入口节点信息和用户输入，参照schema生成准确无误的Cypher查询语句。"
                    "**注意：查询结果中不可以包含嵌入向量等多余属性**\n"
                    "用户范围约束:\n{prefilter}\n"
                    + self.CYPHER_RULES +
                    "仅返回Cypher语句，不要Markdown代码围栏、思考过程或解释。\n"
                    "schema:\n{schema}"
                ),
                HumanMessagePromptTemplate.from_template(
                    "对话历史:\n{chat_history}\n\n入口节点:\n{entry_nodes}\n\n用户输入:\n{query}\n\nCypher语句:"
                ),
            ]
        )
        # Cypher 验证 prompt
        self.validate_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "你是一位Cypher专家，正在审查一位初级开发人员编写的Cypher语句。你需要根据schema和用户输入，检查如下内容：\n"
                    "用户范围约束:\n{prefilter}\n"
                    + self.CYPHER_RULES +
                    "* 根据用户实际问题判断是否需要用户过滤，不要臆造用户浏览意图。\n"
                    "* Cypher语句中是否有任何语法错误？\n"
                    "* Cypher语句中的关系方向是否符合schema中的定义？\n"
                    "* Cypher语句中是否漏定义了变量或使用了未定义的变量？\n"
                    "* Cypher语句检索出的内容能否用于回答用户的问题？\n"
                    '仅返回JSON字符串数组，例如["错误1", "错误2"]。只列出实际存在的问题。'
                    "没有问题时返回 []，不要返回解释文字或Markdown代码围栏。\n"
                    "schema:\n{schema}"
                ),
                HumanMessagePromptTemplate.from_template(
                    "对话历史:\n{chat_history}\n\n入口节点:\n{entry_nodes}\n\n"
                    "用户输入:\n{query}\n\n"
                    "待验证的Cypher语句:\n{cypher}"
                ),
            ]
        )
        # Cypher 校正 prompt
        self.correct_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    "你是一位Cypher专家，正在审查一位初级开发人员编写的Cypher语句。你需要根据schema以及提供的错误信息更正Cypher语句。"
                    "用户范围约束:\n{prefilter}\n"
                    + self.CYPHER_RULES +
                    "必须返回完整、非空的修正查询；不要Markdown代码围栏、思考过程或解释。\n"
                    "schema:\n{schema}"
                ),
                HumanMessagePromptTemplate.from_template(
                    "对话历史:\n{chat_history}\n\n入口节点:\n{entry_nodes}\n\n"
                    "用户输入:\n{query}\n\n"
                    "错误信息:\n{errors}\n\n"
                    "待更正的Cypher语句:\n{cypher}\n\n"
                    "更正后的Cypher语句:"
                ),
            ]
        )

    def _init_embeddings(self):
        """初始化嵌入模型（延迟加载）"""
        if self.embeddings is not None:
            return

        from langchain_core.embeddings import Embeddings
        from sentence_transformers import SentenceTransformer

        model_path = os.getenv("EMBEDDING_MODEL", "./models/bge-base-zh-v1.5")

        class SimpleEmbedding(Embeddings):
            def __init__(self, path):
                self.model = SentenceTransformer(path)

            def embed_query(self, text: str) -> list[float]:
                return self.embed_documents([text])[0]

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                embeddings = self.model.encode(
                    texts, batch_size=64, normalize_embeddings=True
                )
                return [list(map(float, emb)) for emb in embeddings]

        self.embeddings = SimpleEmbedding(model_path)
        logger.info("嵌入模型已加载: %s", model_path)

    def connect(self, config: Optional[Dict[str, Any]] = None) -> None:
        """连接商品目录与知识图谱；图服务不可用时仍保留商品查询。"""
        self._graph_config = dict(config or {})
        if self._graph_config.get("catalog_enabled", True):
            try:
                self._catalog = ProductCatalog.from_project()
            except Exception as error:
                logger.warning("商品目录初始化失败: %s", type(error).__name__)
        self._graph_last_attempt = time.monotonic()
        try:
            self._connect_graph(self._graph_config)
            self._graph_available = True
        except Exception as error:
            self._graph_available = False
            if self.driver is not None:
                self.driver.close()
                self.driver = None
            if self._catalog is None:
                raise
            logger.warning("知识图谱暂不可用，商品目录查询继续提供服务: %s", type(error).__name__)

    def _connect_graph(self, config: Optional[Dict[str, Any]] = None) -> None:
        """连接 Neo4j 并初始化 Cypher 生成组件。"""
        config = config or {}

        # 1、创建Neo4j驱动程序
        neo4j_url = config.get("uri") or config.get("neo4j_url", "bolt://localhost:7687")
        neo4j_user = config.get("user", "neo4j")
        neo4j_password = config.get("password", "")
        neo4j_auth = (neo4j_user, neo4j_password)
        # Neo4j 驱动
        driver_config = {"connection_timeout": 5, "max_transaction_retry_time": 5}
        self.driver = GraphDatabase.driver(neo4j_url, auth=neo4j_auth, **driver_config)

        # 2、获取图数据库schema
        # Neo4j Graph 包装器
        neo4j_graph = Neo4jGraph(
            neo4j_url,
            neo4j_auth[0],  # 连接Neo4j数据库的用户名
            neo4j_auth[1],  # 连接Neo4j数据库的密码
            enhanced_schema=True,  # 提供更详细的节点、关系和属性信息
            timeout=10,
            driver_config=driver_config,
        )
        # Neo4j schema
        self.neo4j_schema = neo4j_graph.schema
        # Neo4j 关系列表
        corrector_schema = [
            Schema(el["start"], el["type"], el["end"])
            for el in neo4j_graph.structured_schema.get("relationships")
        ]

        # 3、初始化 Cypher查询校正器（langchain提供的api）
        self.cypher_corrector = CypherQueryCorrector(corrector_schema)

        # 4、配置 LLM（使用coder模型，对语法处理效果更好）
        # 保持思考模式开启，有助于 Cypher 生成/校验等复杂任务的准确性
        model_name = os.getenv("GRAPHRAG_LLM_MODEL", "qwen3-coder-flash")
        dotenv.load_dotenv()
        model_api_key = os.getenv("DASHSCOPE_API_KEY")
        self.llm = ChatTongyi(model=model_name, api_key=model_api_key)

        logger.info("GraphRAG 已连接到 Neo4j: %s", neo4j_url)

    def _extract_user_prefilter(
        self,
        tracker_state: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """从对话状态中提取用于缩小知识库范围的用户属性。"""
        if not tracker_state:
            return {}

        prefilter: Dict[str, Any] = {}
        for source_key in ("user_attributes", "user_profile"):
            attributes = tracker_state.get(source_key)
            if isinstance(attributes, dict):
                prefilter.update(
                    {
                        key: value
                        for key, value in attributes.items()
                        if value not in (None, "")
                    }
                )

        slots = tracker_state.get("slots") or {}
        if isinstance(slots, dict):
            for key in self.USER_SCOPE_SLOT_KEYS:
                value = slots.get(key)
                if isinstance(value, dict) and "value" in value:
                    value = value["value"]
                if value not in (None, ""):
                    prefilter[key] = value

        if "user_id" in prefilter:
            prefilter["user_id"] = str(prefilter["user_id"])
        return prefilter

    def _format_prefilter(self, prefilter: Dict[str, Any]) -> str:
        """将用户范围约束格式化为提示词文本。"""
        if not prefilter:
            return "无"
        return json.dumps(
            prefilter,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    def _apply_prefilter_to_routes(
        self,
        route_res: List[RouteItem],
        prefilter: Dict[str, Any],
    ) -> List[RouteItem]:
        """使用真实用户ID覆盖LLM路由出的User实体。"""
        user_id = prefilter.get("user_id")
        if not user_id:
            return route_res

        return [
            RouteItem(
                label=item.label,
                entity=str(user_id) if item.label == "User" else item.entity,
            )
            for item in route_res
        ]

    def _build_search_cache_key(
        self,
        query: str,
        top_k: int,
        chat_history: str,
        prefilter: Dict[str, Any],
    ) -> tuple:
        """构造包含用户范围和对话上下文的缓存键。"""
        return (
            query.casefold(),
            top_k,
            chat_history,
            json.dumps(
                prefilter,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
        )
#prefilter = {
#     "user_id": "U10086",        # 用户ID
#     "vip_level": "gold",        # VIP等级
#     "region": "beijing",        # 地区
#     ...
# }
    #prefilter 是用户范围约束——一个字典，包含当前用户的属性信息，用来缩小知识图谱的搜索范围，确保用户只能查到属于自己的数据

    def clear_search_cache(self) -> None:
        """清空检索结果缓存。"""
        self._search_cache.clear()

    def search_cache_info(self) -> Dict[str, Any]:
        """返回检索缓存状态。"""
        return {
            "size": len(self._search_cache),
            "maxsize": self._search_cache.maxsize,
            "ttl": self._search_cache.ttl,
        }

    def _record_matches_prefilter(
        self,
        record: Dict[str, Any],
        prefilter: Dict[str, Any],
    ) -> bool:
        """过滤明显属于其他用户的查询结果。"""
        user_id = prefilter.get("user_id")
        if not user_id:
            return True

        for key, value in record.items():
            if key.split(".")[-1].lower() == "user_id" and value is not None:
                return str(value) == str(user_id)
        return True

    def _extract_json_from_text(self, text: str) -> str:
        """从文本中提取 JSON 部分。
        
        处理 LLM 输出可能包含的额外内容（如思考过程 <think>...</think>、markdown 代码块等）。
        """
        if not text:
            return "[]"
        
        import re
        text = text.strip()
        
        # 1. 移除思考模式的 <think>...</think> 标签内容
        text = re.sub(r'<think>[\s\S]*?</think>', '', text).strip()
        
        # 2. 尝试直接解析
        if text.startswith("[") or text.startswith("{"):
            return text
        
        # 3. 尝试从 markdown 代码块中提取
        code_block_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if code_block_match:
            return code_block_match.group(1).strip()
        
        # 4. 尝试找到 JSON 数组或对象
        json_match = re.search(r'(\[[\s\S]*\]|\{[\s\S]*\})', text)
        if json_match:
            return json_match.group(1)
        
        return "[]"

    async def route_label(self, query):
        """
        路由标签识别：识别标签，抽取实体
        使用LLM识别用户查询中涉及的节点类型和实体
        """

        # 1、填充prompt中的变量
        prompt = self.route_label_prompt.format_prompt(
            optional_label=self.optional_label, query=query
        )

        # 2、调用LLM，获得输出结果
        # with_structured_output方法：输出遵循指定的数据结构（指定的RouteOutput类）
        # 依赖于 function calling 或 tool calling 机制，LangChain 会将数据模型（如 RouteOutput）转换为工具定义（tool definition）
        try:
            llm_output = await self.llm.with_structured_output(RouteOutput).ainvoke(prompt)
            if llm_output is None:
                logger.warning("LLM structured output 返回 None，尝试普通调用方式")
                llm_output = await self.llm.ainvoke(prompt)
                json_str = self._extract_json_from_text(llm_output.content)
                outputs = [RouteItem(**item) for item in json.loads(json_str)]
            else:
                outputs = llm_output.outputs
        except Exception as e:
            # 如果模型不支持 tool call 或调用失败，使用普通调用方式
            logger.warning(f"LLM structured output 调用失败: {e}，尝试普通调用方式")
            llm_output = await self.llm.ainvoke(prompt)
            json_str = self._extract_json_from_text(llm_output.content)
            outputs = [RouteItem(**item) for item in json.loads(json_str)]

        logger.info("入口节点标签与实体:%s", outputs)
        return outputs
    #RouteOutput(outputs=[
    #RouteItem(label="SPU",       entity="华为Mate 40 pro"),   # 是哪款商品
    #RouteItem(label="SKU",       entity="华为Mate 40 pro 8+256GB"),  # 哪款具体配置
    #RouteItem(label="User",      entity="25"),                # 是谁在问（来自user_id）
    # ])

    async def node_retrieval(self, route_res, top_k):
        """
        节点检索：根据标签和实体，检索入口节点
        对于用户节点直接通过Cypher查询获取，对于其他类型的节点则使用混合检索（向量+全文）进行检索
            route_res: 路由结果，包含标签和实体信息
            top_k: 检索返回的节点数量上限
        """
        pairs = []  # 用于存储需要检索的标签-实体对
        retrieved_nodes = {}  # 用于存储检索到的节点结果，以标签为键

        for i in route_res:
            if not i.entity:  # 遍历路由结果中的每一项，如果实体为空则跳过当前项
                continue
            if i.label == "User":  # 如果标签是"User"，则直接使用Cypher查询在数据库中查找用户节点。
                user_node = self.driver.execute_query(
                    "MATCH (u:User) WHERE toString(u.user_id) = $user_id RETURN u;",
                    {"user_id": str(i.entity)},
                )
                retrieved_nodes.setdefault(i.label, []).append(user_node)  # 将结果添加到retrieved_nodes字典中
            else:  # 如果不是用户节点，则将标签和实体作为一个元组添加到pairs列表中，供后续检索使用
                pairs.append((i.label, i.entity))

        if not pairs:  # 如果没有需要检索的标签-实体对，直接返回已找到的节点（通常是用户节点）
            return retrieved_nodes

        # 将标签-实体对分离成两个独立的列表：labels和entities
        labels, entities = zip(*pairs)
        labels, entities = list(labels), list(entities)

        # 对每个实体进行中文分词处理，只保留中英文和数字字符，用" OR "连接，生成全文检索查询文本
        query_texts = [
            " OR ".join(
                [
                    word.strip()
                    for word in jieba.lcut(entity)
                    if re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fa5]+", word.strip())
                ]
            )
            for entity in entities
        ]
        # 对实体进行向量化处理，生成向量表示，用于向量检索
        self._init_embeddings()
        query_vectors = self.embeddings.embed_documents(entities)

        # 为每个标签创建混合检索任务
        tasks = []
        for label, query_text, query_vector in zip(labels, query_texts, query_vectors):
            # 创建HybridRetriever实例（neo4j_graphrag库）
            retriever = HybridRetriever(
                self.driver,
                vector_index_name=label.lower() + "_vector",  # 向量索引名称
                fulltext_index_name=label.lower() + "_fulltext",  # 全文索引名称
            )
            tasks.append(
                # 将同步的检索操作包装为异步任务，以支持并发执行
                asyncio.to_thread(
                    retriever.get_search_results,
                    query_text,
                    query_vector,
                    top_k,
                    effective_search_ratio=2,
                )
            )
        # 并发执行所有检索任务，并等待所有结果返回。
        results = await asyncio.gather(*tasks)

        # 处理检索结果
        for (label, _), result in zip(pairs, results):  # 遍历每一对标签和对应的检索结果
            # 根据标签类型构建结果格式，提取节点名称/值和得分，添加到retrieved_nodes字典中
            retrieved_nodes.setdefault(label, []).extend(
                # 对于非"Attr"标签，使用{标签名}_name作为键
                [
                    {
                        f"{label.lower()}_name": i["node"][f"{label.lower()}_name"],
                        "score": i["score"],
                    }
                    for i in result.records
                ]
                if label != "Attr"
                # 对于"Attr"标签，使用{标签名}_value作为键
                else [
                    {
                        f"{label.lower()}_value": i["node"][f"{label.lower()}_value"],
                        "score": i["score"],
                    }
                    for i in result.records
                ]
            )
        logger.info("入口节点:%s", retrieved_nodes)
        return retrieved_nodes

    @staticmethod
    def _llm_text(content: Any) -> str:
        """兼容模型文本块并剔除思考过程。"""
        if isinstance(content, list):
            content = "\n".join(
                block if isinstance(block, str) else str(block.get("text", ""))
                for block in content if isinstance(block, (str, dict))
            )
        if not isinstance(content, str):
            return ""
        return re.sub(r"<think\b[^>]*>[\s\S]*?</think>", "", content, flags=re.I).strip().lstrip("\ufeff")

    @classmethod
    def _clean_cypher(cls, content: Any) -> str:
        """提取查询并移除孤立围栏，保留Cypher标识符中的单反引号。"""
        text = cls._llm_text(content)
        if not text:
            return ""
        block = re.search(
            r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?:cypher|cql)?[ \t]*\r?\n"
            r"(?P<code>[\s\S]*?)^[ \t]*(?P=fence)[ \t]*$",
            text, flags=re.I | re.M,
        )
        cypher = block.group("code") if block else text
        return re.sub(
            r"^[ \t]*(?:`{3,}|~{3,})[ \t]*(?:cypher|cql)?[ \t]*(?:\r?\n|$)",
            "", cypher, flags=re.I | re.M,
        ).strip()

    @staticmethod
    def _query_parameters(query: str, prefilter: Dict[str, Any]) -> Dict[str, Any]:
        parameters = {"query": query}
        if prefilter.get("user_id") not in (None, ""):
            parameters["user_id"] = str(prefilter["user_id"])
        return parameters

    @classmethod
    def _validation_errors(cls, content: Any) -> List[str]:
        text = cls._llm_text(content)
        block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)
        if block:
            text = block.group(1).strip()
        try:
            errors = json.loads(text)
            if isinstance(errors, list) and all(isinstance(item, str) for item in errors):
                return [item for item in errors if item.strip()]
        except (ValueError, TypeError):
            pass
        # 不能把格式错误的校验输出当成“验证通过”。
        return ["校验模型未返回有效的JSON错误列表，请返回 [] 或错误字符串数组。"]

    async def generate_cypher(
        self,
        query,
        entry_nodes,
        prefilter: Optional[Dict[str, Any]] = None,
        chat_history: str = "",
    ):
        """
        Cypher语句生成：生成 Cypher 语句
        用LLM根据入口节点和用户查询生成Cypher查询语句
        """

        # 1、填充prompt中的变量
        prompt = self.generate_cypher_prompt.format_prompt(
            schema=self.neo4j_schema,
            query=query,
            entry_nodes=entry_nodes,
            prefilter=self._format_prefilter(prefilter or {}),
            chat_history=chat_history,
        )

        # 2、调用LLM
        llm_output = await self.llm.ainvoke(prompt)

        # 3、清理模型输出中的思考过程及代码围栏。
        cypher = self._clean_cypher(llm_output.content)

        logger.info("Cypher生成:%r", cypher)
        return cypher

    async def validate_cypher(
        self,
        query,
        entry_nodes,
        cypher,
        prefilter: Optional[Dict[str, Any]] = None,
        chat_history: str = "",
    ):
        """
        Cypher语句验证：验证 Cypher 语句
        使用 LLM 验证生成的Cypher语句的语法和逻辑正确性
        """

        # 1、使用与正式查询相同的参数进行只读计划检查。
        if not cypher.strip():
            return ["Cypher查询为空，需要重新生成完整查询。"]
        errors = []
        try:
            plan = self.driver.execute_query(
                f"EXPLAIN {cypher}", self._query_parameters(query, prefilter or {}),
            )
            if plan.summary.query_type != "r":
                errors.append("知识检索只允许只读Cypher查询，不允许写入、删除或修改数据库。")
            for status in getattr(plan.summary, "gql_status_objects", []):
                if status.raw_classification == "UNRECOGNIZED":
                    errors.append(status.status_description)
        except Neo4jError as error:
            errors.append(str(error))
        if errors:
            logger.info("Cypher数据库验证:%s", errors)
            return errors

        # 2、验证 Cypher 逻辑是否符合用户查询意图
        prompt = self.validate_cypher_prompt.format_prompt(
            schema=self.neo4j_schema,
            query=query,
            cypher=cypher,
            entry_nodes=entry_nodes,
            prefilter=self._format_prefilter(prefilter or {}),
            chat_history=chat_history,
        )
        llm_output = await self.llm.ainvoke(prompt)

        errors.extend(self._validation_errors(llm_output.content))
        logger.info("Cypher验证:%s", errors)
        return errors

    async def correct_cypher(
        self,
        query,
        entry_nodes,
        cypher,
        errors,
        prefilter: Optional[Dict[str, Any]] = None,
        chat_history: str = "",
    ):
        """
        Cypher语句校正：校正 Cypher 语句
        使用 LLM 进行校正：如果验证失败，则根据错误信息校正Cypher语句。
        """

        # 1、填充prompt中的变量
        prompt = self.correct_cypher_prompt.format_prompt(
            schema=self.neo4j_schema,
            query=query,
            cypher=cypher,
            entry_nodes=entry_nodes,
            errors=errors,
            prefilter=self._format_prefilter(prefilter or {}),
            chat_history=chat_history,
        )

        # 2、调用LLM
        llm_output = await self.llm.ainvoke(prompt)

        # 3、校正结果也必须经过同样的清理。
        cypher = self._clean_cypher(llm_output.content)
        logger.info("Cypher模型校正:%r", cypher)
        return cypher

    def _format_record_as_text(self, record: dict) -> str:
        """将 Cypher 查询结果记录格式化为自然语言文本。
        
        将形如 {'s.sku_name': 'xxx', 'tm.trademark_name': 'yyy'} 的结果
        转换为易于 LLM 理解的文本格式。
        """
        # 字段名映射：将 Cypher 返回的别名映射为友好的中文名
        field_name_map = {
            # SKU 相关
            'sku_name': '商品名称',
            's.sku_name': '商品名称',
            'sku_price': '价格',
            's.sku_price': '价格',
            'sku_desc': '商品描述',
            's.sku_desc': '商品描述',
            # SPU 相关
            'spu_name': 'SPU名称',
            'sp.spu_name': 'SPU名称',
            # 品牌相关
            'trademark_name': '品牌',
            'tm.trademark_name': '品牌',
            # 分类相关
            'category1_name': '一级分类',
            'c1.category1_name': '一级分类',
            'category2_name': '二级分类',
            'c2.category2_name': '二级分类',
            'category3_name': '三级分类',
            'c3.category3_name': '三级分类',
            # 属性相关
            'attr_name': '属性名',
            'a.attr_name': '属性名',
            'attr_value': '属性值',
            'av.attr_value': '属性值',
            # 用户相关
            'user_id': '用户ID',
            'u.user_id': '用户ID',
        }
        
        parts = []
        for key, value in record.items():
            # 尝试获取友好的字段名
            friendly_name = field_name_map.get(key)
            if not friendly_name:
                # 如果没有预定义映射，尝试从键名提取
                # 例如 's.sku_name' -> 'sku_name' -> '商品名称'
                clean_key = key.split('.')[-1] if '.' in key else key
                friendly_name = field_name_map.get(clean_key, clean_key)
            
            # 只添加非空值
            if value is not None and str(value).strip():
                parts.append(f"{friendly_name}: {value}")
        
        return "，".join(parts) if parts else str(record)
    
    def _determine_source(self, record: dict) -> str:
        """根据查询结果字段确定数据来源类型。"""
        keys = set(record.keys())
        key_str = str(keys).lower()
        
        if 'sku' in key_str:
            return "商品信息"
        elif 'spu' in key_str:
            return "产品信息"
        elif 'trademark' in key_str:
            return "品牌信息"
        elif 'category' in key_str:
            return "分类信息"
        elif 'attr' in key_str:
            return "属性信息"
        elif 'user' in key_str:
            return "用户信息"
        else:
            return "知识库"

    async def search(
            self,
            query: Text,
            top_k: int = 5,
            tracker_state: Optional[Dict[Text, Any]] = None
    ) -> List[SearchResult]:
        """
        执行查询
        整个检索流程的主入口，按顺序执行各步骤并返回结果。
        """

        # 如果查询为空，则返回空列表
        query = (query or "").strip()
        if not query:
            return []

        # 提取用户范围约束
        prefilter = self._extract_user_prefilter(tracker_state)
        user_id = prefilter.get("user_id")
        # 获取聊天历史
        chat_history = get_chat_history(tracker_state, user_id) or query

        # 目录、价格和库存以店铺业务表为准，不使用图谱缓存中的旧数据。
        if self._catalog is not None:
            catalog_results = await self._catalog.search(query, top_k, chat_history)
            if catalog_results is not None:
                return catalog_results

        # 图服务启动后可以恢复查询，不必一直保留启动时的失败状态。
        if self._graph_config is not None and not self._graph_available:
            if time.monotonic() - self._graph_last_attempt >= 60:
                self._graph_last_attempt = time.monotonic()
                try:
                    await asyncio.to_thread(self._connect_graph, self._graph_config)
                    self._graph_available = True
                except Exception as error:
                    if self.driver is not None:
                        self.driver.close()
                        self.driver = None
                    logger.warning("知识图谱重连失败: %s", type(error).__name__)
            if not self._graph_available:
                return [SearchResult(
                    text="当前知识查询服务暂不可用，请稍后重试。", score=1.0,
                    metadata={"source": "知识查询服务", "retrieval_error": True},
                )]

        cache_key = self._build_search_cache_key(
            query,
            top_k,
            chat_history,
            prefilter,
        )
        cached_results = self._search_cache.get(cache_key)
        if cached_results is not None:
            logger.info("检索缓存命中: %s", query)
            return list(cached_results)

        # 获取入口节点标签
        route_res = await self.route_label(chat_history)
        route_res = self._apply_prefilter_to_routes(route_res, prefilter)
        # 检索入口节点
        entry_nodes = await self.node_retrieval(route_res, 10)
        # 生成 Cypher 语句
        cypher = await self.generate_cypher(query, entry_nodes, prefilter, chat_history)
        # 每次模型修复后重新检查关系、语法及语义；失败达到上限则停止检索。
        for attempt in range(self.MAX_CYPHER_CORRECTIONS + 1):
            cypher = self._clean_cypher(cypher)
            errors = []
            if not cypher:
                errors.append("模型返回的Cypher查询为空，需要重新生成完整查询。")
            else:
                corrected = self._clean_cypher(self.cypher_corrector(cypher))
                logger.info("Cypher关系校正:%r", corrected)
                if not corrected:
                    errors.append("关系校正器拒绝了查询：节点标签、关系类型或方向不符合schema，请重新生成合法路径。")
                else:
                    cypher = corrected
                    errors = await self.validate_cypher(query, entry_nodes, cypher, prefilter, chat_history)
            if not errors:
                break
            if attempt == self.MAX_CYPHER_CORRECTIONS:
                logger.warning("Cypher校验失败，修复%d次后终止本次检索: %s", attempt, errors)
                return []
            logger.info("Cypher准备第%d次模型修复: %s", attempt + 1, errors)
            cypher = await self.correct_cypher(
                query, entry_nodes, cypher, errors, prefilter, chat_history,
            )
        # 执行 Cypher 语句
        results = []
        query_params = self._query_parameters(query, prefilter)
        try:
            records = self.driver.execute_query(cypher, query_params).records
            for rec in records:
                record_dict = dict(rec)
                if not self._record_matches_prefilter(record_dict, prefilter):
                    continue
                # 格式化为自然语言文本
                text = self._format_record_as_text(record_dict)
                # 确定数据来源
                source = self._determine_source(record_dict)
                # 构建 SearchResult，设置友好的 text 和 metadata
                results.append(SearchResult(
                    text=text,
                    metadata={
                        "source": source,
                        "backend": "neo4j",
                        "raw_data": record_dict,
                        "prefilter": prefilter,
                    },
                    score=1.0
                ))
        except Exception as e:
            logger.warning("执行Cypher语句异常: %s", e)
            return []
        if results:
            self._search_cache[cache_key] = list(results)
        logger.info("检索结果: %s", results)
        return results

    def close(self):
        """关闭连接"""
        if self._catalog is not None:
            self._catalog.close()
        if self.driver:
            self.driver.close()
            logger.info("Neo4j 连接已关闭")


if __name__ == "__main__":
    # 检索测试
    import asyncio
    from dotenv import load_dotenv
    load_dotenv()

    neo4j_url = "bolt://127.0.0.1:7687"
    neo4j_user = "neo4j"
    neo4j_password = os.getenv("NEO4J_PASSWORD", "Atguigu.123")


    async def demo_retrieval(query):
        """测试检索过程"""
        graphrag = GraphRAG()
        graphrag.connect({
            "uri": neo4j_url,
            "user": neo4j_user,
            "password": neo4j_password,
        })
        results = await graphrag.search(
            query,
            top_k=5,
            tracker_state={
                "slots": {"user_id": "35"},
                "events": [{"event": "user", "text": query}],
            },
        )
        print(f"检索结果: {len(results)} 条")
        for i, r in enumerate(results):
            print(f"{i+1}. {r.text[:200] if len(r.text) > 200 else r.text}")
        graphrag.close()


    #query = "手机有哪些商品？"
    #query = "白色256GB的手机有哪些？"
    # query = "非有机的大米有哪些，都是什么品牌的？"
    #query = "我想找一款16英寸左右，32G内存2TB硬盘的笔记本，屏幕要求2.5K以上"
    # query = "我之前看到过一款平板电视还不错，我记得是70多寸8K的，能帮我找下是哪个吗"
    # query = "有没有带保湿功能的润唇膏，都是什么品牌的，帮我详细介绍下"
    query = "帮我推荐oppo的手机"
    asyncio.run(demo_retrieval(query))
