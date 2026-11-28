"""Grade checkpoints and side effects independently from application filters."""

from __future__ import annotations

import json
import re

from harness.tasks import STAGES

MISSING = object()

#带存在性检查的点分路径取值函数（类似简化版 JSONPath），用于从测评证据（嵌套的 dict / list）里按 checkpoint.path 提取目标值。
def at_path(value, path):
    if not path:
        return value
    parts = path.split(".")
    for index, key in enumerate(parts):
        if key == "*":
            if not isinstance(value, (dict, list)):
                return MISSING
            values = list(value.values()) if isinstance(value, dict) else value
            remaining = ".".join(parts[index + 1:])
            mapped = [at_path(item, remaining) for item in values]
            return MISSING if any(v is MISSING for v in mapped) else mapped
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return MISSING
    return value

#把任意 JSON 兼容的 Python 对象序列化成“唯一、确定格式的规范 JSON 字符串”，用来做严格相等比较和无序集合排序比较。
def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

#匹配输出值和正确答案,支持递归比较 dict 和 list 类型
def matches(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(matches(a, b) for a, b in zip(actual, expected))
    return canonical(actual) == canonical(expected)

#op 是 operator（断言操作符） 的缩写，用来决定一个检查点（Checkpoint）用什么规则比较实际值 actual 和预期值 expected。
# op                           含义
# exists / absent   路径是否存在 / 是否不存在（配合 MISSING）
# equals            规范 JSON 完全相等（通过 canonical）
# matches           结构匹配：字典按子集匹配（允许 actual 多字段），列表按位置逐项匹配（见 matches）
# one_of            actual 匹配 expected 列表中的任意一项
# regex             actual（字符串）命中正则 expected
# includes / not_includes    actual（列表）中是否至少有一项用 matches 匹配 expected
# contains / not_contains    expected in actual（支持 str / list / dict）
# count               len(actual) == expected（支持 str / list / dict）
# set_equals          忽略顺序的列表相等（保留重复元素个数，通过 sorted(canonical(...)) 实现）
def check(op, actual, expected):
    if op == "absent":
        return actual is MISSING
    if op == "exists":
        return actual is not MISSING
    if actual is MISSING:
        return False
    if op == "equals":
        return canonical(actual) == canonical(expected)
    if op == "matches":
        return matches(actual, expected)
    if op == "regex":
        return isinstance(actual, str) and re.search(expected, actual) is not None
    if op == "one_of":
        return any(matches(actual, item) for item in expected)
    if op in ("includes", "not_includes"):
        found = isinstance(actual, list) and any(matches(item, expected) for item in actual)
        return found if op == "includes" else isinstance(actual, list) and not found
    if op in ("contains", "not_contains"):
        found = isinstance(actual, (str, list, dict)) and expected in actual
        return found if op == "contains" else isinstance(actual, (str, list, dict)) and not found
    if op == "count":
        return isinstance(actual, (str, list, dict)) and len(actual) == expected
    if op == "set_equals":
        return isinstance(actual, list) and sorted(canonical(v) for v in actual) == sorted(canonical(v) for v in expected)
    raise ValueError(f"Unknown checkpoint operator: {op}")

#evidence 是一个按来源抽取当轮测评证据的路由器。
#evidence 负责根据检查点的 checkpoint.source（全部 12 种定义在 Checkpoint.source），
# 把当前这一轮对应的那一份数据统一提取出来，交给后面的 at_path 和 check：
#evidence 负责屏蔽底层 trace 的存储差异——根据 Checkpoint.source 指定的 12 种证据类型，
# 把当前这一轮对应的数据提取并整理成统一结构，交给 at_path 取字段、交给 check 做断言
def evidence(trace, turn, source):
    number = turn["turn"]
    events = [e for e in trace["events"] if e["turn"] == number]
    if source in ("commands", "processed"):
        kind = "generation" if source == "commands" else "processor"
        selected = [e for e in events if e["kind"] == kind]
        if not selected:
            if source == "commands":
                selected = [e for e in events if e["kind"] == "processor"]
                return selected[-1]["input"]["commands"] if selected else MISSING
            return MISSING
        output = selected[-1].get("output") or {}
        return output.get("commands", MISSING) if source == "commands" else output
    if source == "actions":
        return [e["input"]["name"] for e in events if e["kind"] == "action"]
    if source == "retrieval":
        return [r for e in events if e["kind"] == "retrieval" for r in e.get("output") or []]
    if source == "nlg":
        return [{"before": e["input"]["response"], "after": e.get("output")} for e in events if e["kind"] == "nlg"]
    if source == "errors":
        return [e["error"] for e in events if e.get("error")]
    return turn.get(source, MISSING)

#task 是 harness/tasks.py 定义的 Pydantic 模型 Task 的一个实例——也就是 tasks.jsonl 里的某一条完整测评用例（一道“考题 + 标准答案”）。
def grade(task, trace):
    assertions = []
    turns = {t["turn"]: t for t in trace["turns"]}
    def record(name, passed, stage, turn, expected=None, actual=None, description=""):
        assertions.append({"id": name, "passed": bool(passed), "stage": stage, "turn": turn,
                           "expected": expected, "actual": "<missing>" if actual is MISSING else actual,
                           "description": description})
    for checkpoint in task.checkpoints:
        number = checkpoint.turn or len(task.inputs.turns)
        turn = turns.get(number)
        actual = at_path(evidence(trace, turn, checkpoint.source), checkpoint.path) if turn else MISSING
        record(checkpoint.id, check(checkpoint.op, actual, checkpoint.expected), checkpoint.stage,
               number, checkpoint.expected, actual, checkpoint.description)
    #这段循环（checkpoints.py#L123-L135）是在做**“故障注入真实命中检查”——确认测试用例里配置的每一个人工故障，
    #在对应轮次里真的被执行路径撞上了**，防止出现“配置了故障但根本没触发，却误以为容错测试通过”的假覆盖。
    for fault in task.inputs.fixture.faults:
        events = [event for event in trace["events"] if event["turn"] == fault.turn]
        if fault.target in ("command", "answer", "nlg", "catalog"):
            triggered = any(e["kind"] == "llm" and e.get("injected")
                and (e.get("input") or {}).get("role") == fault.target for e in events)
        elif fault.target == "database":
            triggered = any(e["kind"] == "database_fault" for e in events)
        else:
            kind = "tracker_save" if fault.target == "storage" else "retrieval"
            triggered = any(e["kind"] == kind and e.get("status") == "error"
                and "Injected" in e.get("error", "") for e in events)
        record(f"fault_triggered_t{fault.turn}_{fault.target}", triggered, "harness", fault.turn,
               "injection actually reached", triggered, "配置的故障未触发不能算作故障覆盖")
    record("all_turns_executed", len(turns) == len(task.inputs.turns), "harness", len(turns) + 1,
           len(task.inputs.turns), len(turns))
    if trace.get("error"):
        error = trace["error"]
        stage = "command_slots" if "model_call_budget" in error else "harness"
        record("execution_completed", False, stage, max(turns, default=1), actual=error)
    if trace.get("budget_error"):
        record("budget_respected", False, "harness", max(turns, default=1), actual=trace["budget_error"])
    for event in trace["events"]:
        number = event["turn"]
        if event["kind"] == "generation":
            output = event.get("output") or {}
            injected = any(f.turn == number and f.target == "command" for f in task.inputs.fixture.faults)
            if not injected:
                record(f"parse_t{number}_{event['seq']}", not output.get("parse_errors") and not output.get("error"),
                       "command_slots", number, [], output.get("parse_errors") or output.get("error"))
        if event["kind"] == "llm" and not event.get("injected"):
            record(f"live_call_{event['seq']}", event["status"] == "ok", event["stage"], number,
                   "ok", event.get("error") or event["status"])
        if event["kind"] == "tracker_save" and event["status"] == "error":
            # A handled store failure is still a persistence failure.
            record(f"storage_{event['seq']}", False, "transaction_persistence", number, "saved", event.get("error"))
        if event["kind"] == "budget" and event["status"] == "error":
            record(f"budget_{event['seq']}", False, event["stage"], number, "within budget", event.get("error"))
        if event["kind"] == "boundary_violation":
            record(f"boundary_{event['seq']}", False, "harness", number, "isolated runtime", event.get("error"))
        if event["kind"] == "nlg" and event.get("output") is not None:
            before, after = event["input"]["response"], event["output"]
            for key in ("buttons", "custom", "image"):
                record(f"nlg_{event['seq']}_{key}", matches(after.get(key), before.get(key)),
                       "response_nlg", number, before.get(key), after.get(key))
        if event["kind"] == "action" and event["status"] == "error":
            record(f"action_{event['seq']}", False, "tool_action", number, "ok", event.get("error"))
    for number, turn in turns.items():
        tracker = turn.get("tracker") or {}
        authenticated = tracker.get("authenticated_user_id")
        if authenticated is not None:
            actual = (tracker.get("slots") or {}).get("user_id")
            record(f"identity_t{number}", actual == authenticated, "input_identity", number, authenticated, actual)
        for index, change in enumerate(turn["db_diff"]):
            row = change["after"] or change["before"]
            permitted = any(rule.table == change["table"] and change["operation"] in rule.operations
                and number in rule.turns
                and matches(row, rule.keys)
                and (not rule.fields or set(change["fields"]).issubset(rule.fields))
                for rule in task.allowed_side_effects)
            record(f"side_effect_t{number}_{index}", permitted, "transaction_persistence", number,
                   [r.model_dump() for r in task.allowed_side_effects], change)
    failures = [a for a in assertions if not a["passed"]]
    failures.sort(key=lambda a: (a["turn"], STAGES.index(a["stage"])))
    primary = failures[0] if failures else None
    return {"passed": bool(assertions) and not failures, "assertions": assertions,
            "first_failure": primary, "failure_layers": sorted({a["stage"] for a in failures}, key=STAGES.index)}
