"""Passive snapshots: never call tracker.to_dict(), which commits its current turn."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import time
import uuid

#jsonable 是一个递归对象清洗函数，用来把 Python 里各种复杂的运行时对象，
# 统一转换成纯 JSON 可序列化的数据（dict、list、str、int、float、bool、None），
# 确保写 trace 和测评报告 JSON 时不会报 TypeError: Object is not JSON serializable，也方便后面做快照比对（diff）。
def jsonable(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if is_dataclass(value):
        return jsonable(asdict(value))
    if hasattr(value, "as_dict"):
        return jsonable(value.as_dict())
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)

#tracker完整状态的快照
def snapshot(tracker):
    if tracker is None:
        return None
    frame = tracker.dialogue_stack.top_flow_frame()
    return deepcopy(jsonable({
        "sender_id": tracker.sender_id, "slots": tracker.get_all_slots(), "active_flow": tracker.active_flow,
        "authenticated_user_id": getattr(tracker, "_authenticated_user_id", None),
        "collecting": frame.slot_to_collect if frame else None,
        "stack": tracker.dialogue_stack.as_dict(),
        "history": tracker.get_conversation_history(),
        "latest_action": tracker.latest_action_name,
    }))


def command_signature(command):
    #StartFlowCommand
    #{"flow": "apply_postsale", "command": "start_flow"}
    #SetSlotCommand
    #{"name": "order_id", "value": "a-pending", "extractor": "llm", "command": "set_slot"}#
    value = command.as_dict()
    return {key: jsonable(value[key]) for key in ("command", "flow", "name", "value") if key in value}


class Trace:
    def __init__(self, budgets, faults=()):
        self.id = uuid.uuid4().hex
        self.budgets, self.faults = budgets, list(faults)
        self.deadline = time.perf_counter() + budgets.timeout_seconds
        self.model_calls = 0
        self.budget_error = None
        self.turn = 0
        self.events = []
        self.turns = []
        self.sink = None# sink 被赋值为一个 save_partial 函数，作用是把当前已产生的 trace 数据脱敏后写进 partial.json 文件。

    def emit(self):
        if self.sink:
            self.sink()
    #Trace.fault 是故障注入查询开关——用来问一句：“在当前第 self.turn 轮里，测试用例有没有要求让 target 这个组件故意出故障？”
    def fault(self, target):
        return next((f for f in self.faults if f.turn == self.turn and f.target == target), None)

    def start(self, stage, kind, inputs=None):
        event = {"seq": len(self.events) + 1, "turn": self.turn, "stage": stage,
                 "kind": kind, "input": deepcopy(jsonable(inputs)), "status": "running",
                 "_start": time.perf_counter()}
        self.events.append(event)
        self.emit()
        return event

    def finish(self, event, output=None, error=None):
        event["duration_ms"] = round((time.perf_counter() - event.pop("_start")) * 1000, 3)
        event["status"] = "error" if error else "ok"
        if error:
            event["error"] = str(error)
        event["output"] = deepcopy(jsonable(output))
        self.emit()

    def export(self):
        # Finish interrupted spans without losing the evidence for timeouts/cancellation.
        for event in self.events:
            if event["status"] == "running":
                self.finish(event, error="Interrupted")
        return {"trace_id": self.id, "model_calls": self.model_calls, "budget_error": self.budget_error,
                "events": self.events, "turns": self.turns}
