from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from wj_ai.core.domain import Domain
from wj_ai.core.tracker import BotMessage, DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.dialogue_understanding.generator.command_parser import CommandParser
from wj_ai.dialogue_understanding.generator.prompt_builder import PromptBuilder
from wj_ai.nlg.response_rephraser import REPHRASE_PROMPT_TEMPLATE, STYLE_DESCRIPTIONS
from wj_ai.policies.enterprise_search_policy import EnterpriseSearchPolicy

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "finetune"
TASKS = ("command", "nlg", "rag_answer", "chitchat", "retrieval_route", "cypher_generate", "cypher_validate", "cypher_correct")
SPLITS = ("train", "validation", "test")
PROTECTED = {"user_id", "order_query_scope", "goto", "postsale_eligible", "order_status"}
SYNTHETIC_PHONES = {"13800000001", "13900000002", "13700000003"}
#核心函数

def sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

#将jsonl文件读取为python字典列表
def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected object")
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows

#将python字典列表写入jsonl文件
def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def source_fingerprint() -> dict:
    paths = [
        ROOT / "wj_ai/dialogue_understanding/generator/templates/command_prompt.jinja2",
        ROOT / "wj_ai/dialogue_understanding/generator/prompt_builder.py",
        ROOT / "wj_ai/dialogue_understanding/generator/command_parser.py",
        ROOT / "wj_ai/nlg/response_rephraser.py",
        ROOT / "wj_ai/policies/enterprise_search_policy.py",
        ROOT / "wj_ai/core/tracker.py",
        ROOT / "ecs_demo/addons/information_retrieval.py",
        *sorted((ROOT / "wj_ai/dialogue_understanding/commands").glob("*.py")),
        *sorted((ROOT / "ecs_demo/domain").glob("*.yml")),
        *sorted((ROOT / "ecs_demo/data/flows").glob("*.yml")),
    ]
    files = {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path.read_bytes()) for path in paths}
    return {"sha256": sha(json_text(files)), "files": files}

#对种子数据的具体内容做检查，判断是否有隐私问题，凡是看起来像真实凭证、真实业务标识、真实手机号、真实邮箱，或带敏感字段名的数据，都会在加载种子时被拦下抛异常。
def privacy_errors(row: dict) -> list[str]:
    text = json_text(row)
    errors = []
    if re.search(r"(?:sk-[A-Za-z0-9_-]{16,}|(?:mysql|neo4j|redis)://[^\s\"]+@)", text):
        errors.append("possible credential")
    if re.search(r'"(?:password|api_key|cookie|token|authorization)"\s*:', text, re.I):
        errors.append("credential field")
    if re.search(r"(?:ord|rec|pts)_demo_", text):
        errors.append("business demo identifier; replace with an ord_ft_/rec_ft_ fixture")
    phones = set(re.findall(r"(?<!\d)1[3-9]\d{9}(?!\d)", text))
    if phones - SYNTHETIC_PHONES:
        errors.append("unapproved phone number")
    for address in re.findall(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text):
        if not address.endswith(("@example.invalid", "@example.com")):
            errors.append("unapproved email")
    return errors

#对大模型生成的命令进行严格解析，确保符合要求，如命令数量为1，命令类型为decision/current-slot，命令参数为JSON字符串等。
def strict_commands(text: str, *, flow_ids: set[str], domain: Domain, context: dict) -> list[dict]:
    if not isinstance(text, str) or not text.strip() or any(mark in text for mark in ("```", "<think", "</think>")):
        raise ValueError("empty output or reasoning/Markdown wrapper")
    lines = text.strip().splitlines()
    if any(not line.strip() or line.lstrip().startswith(("#", "//", "- ")) for line in lines):
        raise ValueError("blank line, comment, or list wrapper")
    # The runtime parser deliberately accepts prefixes and strips wrappers. Evaluation
    # must inspect the complete raw reply before that forgiving parser sees it.
    raw = text.strip()
    simple = {"help", "knowledge_answer", "chitchat", "cannot_handle", "clarify", "human_handoff", "cancel flow"}
    declared_value = None
    if raw not in simple and not re.fullmatch(r"(?:start|change) flow [A-Za-z0-9_-]+", raw):
        match = re.fullmatch(r"set slot ([A-Za-z_][A-Za-z0-9_-]*) (.+)", raw)
        if not match:
            raise ValueError("not a complete canonical DSL command")
        try:
            declared_value = json.loads(match.group(2))
        except ValueError as error:
            raise ValueError("slot value must be a JSON string, number or boolean") from error
    parsed = CommandParser().parse(text)
    if parsed.errors or len(parsed.commands) != len(lines):
        raise ValueError("partial or invalid command parse")
    # Current production prompt requires a single decision/current-slot command per turn.
    if len(parsed.commands) != 1:
        raise ValueError("multiple commands in one turn")
    command = parsed.commands[0].as_dict()
    kind = command.get("command")
    allowed = {"start_flow", "cancel_flow", "change_flow", "set_slot", "help", "knowledge_answer",
               "chitchat_answer", "cannot_handle", "clarify", "human_handoff"}
    # ChitChatAnswerCommand's registered command name is read from the actual parser.
    if kind not in allowed and lines[0].strip() != "chitchat":
        raise ValueError(f"unsupported command: {kind}")
    flow_id, requested = context.get("active_flow"), context.get("requested_slot")
    if kind in {"start_flow", "change_flow"} and command.get("flow") not in flow_ids:
        raise ValueError("unknown flow")
    if kind == "start_flow" and flow_id:
        raise ValueError("cannot start a new flow during collection")
    if kind in {"change_flow", "cancel_flow"} and not flow_id:
        raise ValueError("cannot change/cancel an absent flow")
    if kind == "set_slot":
        name, value = command.get("name"), command.get("value")
        if not flow_id or name != requested or name in PROTECTED or name not in domain.slots:
            raise ValueError("unauthorized/non-current slot")
        slot = domain.slots[name]
        if slot.type_name == "categorical" and value not in slot.values:
            raise ValueError("categorical value is not canonical")
        if slot.type_name == "bool" and (type(value) is not bool or type(declared_value) is not bool):
            raise ValueError("boolean slot requires true/false")
        if slot.type_name == "text":
            # SetSlotCommand.run converts numeric parser values back to text. Check
            # that this real conversion preserves the declared text (e.g. a phone).
            if not isinstance(declared_value, str) or str(value) != declared_value:
                raise ValueError("text slot requires a runtime-preserved JSON string")
            command["value"] = str(value)
    return [{key: value for key, value in command.items() if key != "extractor"}]


def _literal(node: ast.AST, rules: str) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal(node.left, rules) + _literal(node.right, rules)
    if isinstance(node, ast.Attribute) and node.attr == "CYPHER_RULES":
        return rules
    raise ValueError("Retrieval prompt changed: update the source-only AST extractor")

#根据不同的检索任务，返回不同的检索模板，如路由模板、生成模板、验证模板、修正模板等
def retrieval_templates() -> dict:
    """Read prompt literals without importing GraphRAG or connecting/loading embeddings."""
    tree = ast.parse((ROOT / "ecs_demo/addons/information_retrieval.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GraphRAG")
    rules_node = next(node for node in cls.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "CYPHER_RULES" for target in node.targets))
    rules = ast.literal_eval(rules_node.value)
    init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    names = {"route_label_prompt": "retrieval_route", "generate_cypher_prompt": "cypher_generate",
             "validate_cypher_prompt": "cypher_validate", "correct_cypher_prompt": "cypher_correct"}
    prompts = {}
    optional_label = ""
    for node in init.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Attribute):
            continue
        name = node.targets[0].attr
        if name == "optional_label":
            optional_label = ast.literal_eval(node.value)
        if name not in names:
            continue
        parts = []
        for call in node.value.args[0].elts:
            role = "system" if call.func.value.id == "SystemMessagePromptTemplate" else "user"
            parts.append({"role": role, "content": _literal(call.args[0], rules)})
        prompts[names[name]] = parts
    if set(prompts) != set(names.values()):
        raise ValueError("Missing retrieval prompts")
    return {"prompts": prompts, "optional_label": optional_label}

#渲染器类，负责将种子数据渲染为大模型可以理解的格式，手动渲染tracker里面的内容，然后渲染给提示词模板，context模拟的就是对话的上下文
class Renderer:
    def __init__(self):
        self.domain = Domain.load(ROOT / "ecs_demo/domain")
        self.flows = FlowLoader().load(ROOT / "ecs_demo/data/flows")
        self.flow_ids = {flow.id for flow in self.flows}
        self.prompt_builder = PromptBuilder()
        self.retrieval = retrieval_templates()

    def render(self, row: dict) -> list[dict]:
        task, context = row["task"], row.get("context", {})
        if task == "command":
            tracker = DialogueStateTracker(row["id"], slots=deepcopy(self.domain.slots))
            tracker.bind_user("FT_USER_A")
            for key, value in context.get("slots", {}).items():
                if key == "user_id":
                    raise ValueError("identity is fixed by the renderer")
                tracker.set_slot(key, value)
            if context.get("active_flow"):
                flow = self.flows.get_flow(context["active_flow"])
                if not flow:
                    raise ValueError("unknown context flow")
                slot = context.get("requested_slot")
                step = next((step for step in flow.steps if step.collect == slot), None)
                if step is None:
                    raise ValueError("requested slot is not collected by the flow")
                tracker.start_flow(flow.id, step_id=step.id)
                tracker.dialogue_stack.top_flow_frame().slot_to_collect = slot
            for message in context.get("history", []):
                if message["role"] == "user":
                    tracker.update_with_message(UserMessage(text=message["content"]))
                elif message["role"] == "assistant":
                    tracker.add_bot_message(BotMessage(text=message["content"]))
                else:
                    raise ValueError("history role must be user/assistant")
            tracker.update_with_message(UserMessage(text=row["input"]))
            return self.prompt_builder.build_messages(tracker, self.domain, self.flows.flows)
        if task == "nlg":
            prompt = REPHRASE_PROMPT_TEMPLATE.format(
                original_text=row["input"], style=STYLE_DESCRIPTIONS[context.get("style", "friendly")],
                language="zh", slot_instruction="7. 保留所有{xxx}格式的占位符不变",
            )
            return [{"role": "user", "content": prompt}]
        if task == "rag_answer":
            documents = context.get("documents", [])
            if not documents:
                raise ValueError("RAG generation needs retrieved documents; empty search bypasses it in production")
            evidence = "\n\n".join(f"{index}. {doc['source']}\n{doc['content']}" for index, doc in enumerate(documents, 1))
            prompt = EnterpriseSearchPolicy.RAG_PROMPT_TEMPLATE.format(context=evidence, question=row["input"])
            return [{"role": "user", "content": prompt}]
        if task == "chitchat":
            tracker = DialogueStateTracker(row["id"])
            for message in context.get("history", []):
                if message["role"] == "user":
                    tracker.update_with_message(UserMessage(text=message["content"]))
                elif message["role"] == "assistant":
                    tracker.add_bot_message(BotMessage(text=message["content"]))
                else:
                    raise ValueError("history role must be user/assistant")
            tracker.update_with_message(UserMessage(text=row["input"]))
            return [{"role": "system", "content": EnterpriseSearchPolicy.CHITCHAT_PROMPT_TEMPLATE},
                    *tracker.get_messages_for_llm(max_turns=EnterpriseSearchPolicy.CHITCHAT_HISTORY_TURNS)]
        arguments = {"optional_label": self.retrieval["optional_label"], "query": row["input"],
                     "schema": context.get("schema", ""), "chat_history": context.get("chat_history", ""),
                     "entry_nodes": context.get("entry_nodes", "[]"),
                     "prefilter": json.dumps(context.get("prefilter", {}), ensure_ascii=False, sort_keys=True)
                     if context.get("prefilter") else "无", "cypher": context.get("cypher", ""),
                     "errors": context.get("errors", "")}
        return [{"role": item["role"], "content": item["content"].format(**arguments)}
                for item in self.retrieval["prompts"][task]]

#emantic_errors 是分任务的语义判卷器：命令要能严格解析、文本要保事实且不越界、JSON 要结构正确、Cypher 要只读且参数/作用域/返回齐全。
# 它在构建时校验标准答案、在评分时校验模型输出，保证数据集和评测结果都“语义干净”。
def semantic_errors(row: dict, text: str, renderer: Renderer) -> list[str]:
    task, context = row["task"], row.get("context", {})
    if not isinstance(text, str):
        return ["output is not text"]
    if task == "command":
        try:
            strict_commands(text, flow_ids=renderer.flow_ids, domain=renderer.domain, context=context)
        except (ValueError, TypeError) as error:
            return [str(error)]
    elif task in {"nlg", "rag_answer", "chitchat"}:
        if not text.strip():
            return ["empty answer"]
        if "```" in text or "<think" in text:
            return ["wrapped answer"]
        numbers = r"\d+(?:\.\d+)?"
        if task == "nlg" and Counter(re.findall(numbers, row["input"])) != Counter(re.findall(numbers, text)):
            return ["changed numeric facts"]
        identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*", row["input"])
        if task == "nlg" and any(item not in text for item in identifiers):
            return ["changed identifier"]
        for term in row.get("required_terms", []):
            if term not in text:
                return [f"missing fact: {term}"]
        for term in row.get("forbidden_terms", []):
            if term in text:
                return [f"unsupported claim: {term}"]
        if task == "nlg" and set(re.findall(r"\{\w+\}", row["input"])) != set(re.findall(r"\{\w+\}", text)):
            return ["changed placeholder"]
        if task == "rag_answer":
            if row["output"] == "[NO_RAG_ANSWER]":
                return [] if text.strip() == "[NO_RAG_ANSWER]" else ["missing insufficient-evidence sentinel"]
            evidence = "\n".join(doc["content"] for doc in context["documents"])
            if set(re.findall(numbers, text)) - set(re.findall(numbers, evidence)):
                return ["numeric claim absent from evidence"]
    elif task in {"retrieval_route", "cypher_validate"}:
        try:
            result = json.loads(text)
        except (ValueError, TypeError):
            return ["not strict JSON"]
        if not isinstance(result, list):
            return ["expected JSON array"]
        if task == "cypher_validate" and not all(isinstance(item, str) for item in result):
            return ["expected string errors"]
        if task == "retrieval_route":
            labels = {"Category1", "Category2", "Category3", "Trademark", "SPU", "SKU", "Attr", "User"}
            if any(not isinstance(item, dict) or set(item) != {"label", "entity"}
                   or item["label"] not in labels or not isinstance(item["entity"], str) for item in result):
                return ["invalid routing entity"]
    else:
        if not text.strip() or "```" in text or "<think" in text:
            return ["empty or wrapped Cypher"]
        if re.search(r"\b(CREATE|DELETE|DETACH|SET|REMOVE|MERGE|DROP|LOAD|CALL|FOREACH)\b", text, re.I):
            return ["non-read-only Cypher or unsupported procedure"]
        if set(re.findall(r"\$(\w+)", text)) - {"query", "user_id"}:
            return ["unknown query parameter"]
        if context.get("private") and ("$user_id" not in text or "toString(u.user_id)" not in text):
            return ["missing private-user scope"]
        if not context.get("private") and "$user_id" in text:
            return ["unnecessary private-user scope"]
        if not re.search(r"\bRETURN\b", text, re.I):
            return ["missing RETURN"]
    return []

#load_seeds 是种子数据的“加载 + 全面质检”入口。它不只是把 *.jsonl 读进来，
# 还会对每一条种子做一整套合法性、去重、隐私、渲染和语义校验，全部通过后才返回干净的 list[dict]
def load_seeds(directory: Path) -> list[dict]:
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise ValueError("No seed files; run `python -m finetune seed` first")
    rows = [row for file in files for row in read_jsonl(file)]
    renderer, ids, groups, signatures, utterances = Renderer(), set(), {}, {}, {}
    for row in rows:
        required = {"id", "group_id", "task", "split", "label", "input", "output", "source", "human_reviewed"}
        if not required.issubset(row) or row["task"] not in TASKS or row["split"] not in SPLITS:
            raise ValueError(f"Invalid seed schema: {row.get('id')}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate id: {row['id']}")
        ids.add(row["id"])
        if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError(f"Group split leakage: {row['group_id']}")
        # Reusing a user utterance with another collect state is useful, but it
        # must stay in the same split. This catches fake holdouts by state alone.
        utterance_key = (row["task"], row["input"].strip())
        if utterances.setdefault(utterance_key, row["split"]) != row["split"]:
            raise ValueError(f"Utterance split leakage: {row['id']}")
        if privacy_errors(row):
            raise ValueError(f"{row['id']}: {privacy_errors(row)}")
        if row["input"].strip().startswith("/SetSlots("):
            raise ValueError("Buttons bypass the model and are not SFT targets")
        messages = renderer.render(row)
        signature = sha(json_text(messages))
        if signature in signatures:
            raise ValueError(f"Duplicate rendered input: {row['id']} / {signatures[signature]}")
        signatures[signature] = row["id"]
        errors = semantic_errors(row, row["output"], renderer)
        if errors:
            raise ValueError(f"{row['id']}: invalid gold: {errors}")
    for task in {row["task"] for row in rows}:
        if {row["split"] for row in rows if row["task"] == task} != set(SPLITS):
            raise ValueError(f"Task has an empty split: {task}")
    return rows
