"""Versioned task contract. Only TaskInput crosses the agent execution boundary."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

STAGES = ("input_identity", "command_slots", "flow_policy", "tool_action",
          "transaction_persistence", "response_nlg", "api_frontend", "harness")
DOMAIN_COUNTS = {"intent": 35, "slots": 25, "order": 25, "cancel": 15,
                 "postsale": 25, "logistics": 15, "session": 15,
                 "permission": 15, "response": 10, "knowledge": 20}
Stage = Literal["input_identity", "command_slots", "flow_policy", "tool_action",
                "transaction_persistence", "response_nlg", "api_frontend", "harness"]

#定义了一系列的pydantic模型进行校验，主要是；两大类：
#TaskInput：运行时的上下文环境
#Task：把"给模型喂什么输入、模型做完后怎么判对错、允许产生哪些副作用"这三件事全部打包在一起。对应的数据在tasks.json文件中。200条
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Identity(StrictModel):
    user_id: Literal["1001", "1002", "1003"] = "1001"
    role: Literal["user", "admin"] = "user"


class InitialState(StrictModel):
    slots: dict[str, Any] = Field(default_factory=dict)
    flow: str | None = None
    step: str = "START"
    collecting: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


class Mutation(StrictModel):
    turn: int = Field(ge=1)
    order_id: str
    status: str | None = None
    delivered_age_seconds: int | None = None


class Fault(StrictModel):
    turn: int = Field(ge=1)
    target: Literal["command", "answer", "nlg", "catalog", "retrieval", "database", "storage"]
    kind: Literal["unavailable", "malformed"] = "unavailable"


class Fixture(StrictModel):
    empty_orders: bool = False
    multiple_orders: bool = False
    order_status: dict[str, str] = Field(default_factory=dict)
    delivered_age_seconds: dict[str, int] = Field(default_factory=dict)
    mutations: list[Mutation] = Field(default_factory=list)
    faults: list[Fault] = Field(default_factory=list)


class ConcurrentMessage(StrictModel):
    text: str = Field(min_length=1)
    session: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    identity: Identity = Field(default_factory=Identity)


class Turn(StrictModel):
    text: str | None = None
    button: str | None = None
    operation: Literal["message", "reload", "restart", "logout", "login", "switch_user"] = "message"
    session: str = Field(default="main", pattern=r"^[a-z][a-z0-9_]*$")
    identity: Identity | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    peers: list[ConcurrentMessage] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_payload(self):
        if self.operation == "message" and (bool(self.text) == bool(self.button)):
            raise ValueError("message turn needs exactly one of text/button")
        if self.operation != "message" and (self.text is not None or self.button is not None):
            raise ValueError("control turn cannot contain a message")
        if self.operation in ("login", "switch_user") and self.identity is None:
            raise ValueError("login/switch_user needs an identity")
        if self.peers and (self.operation != "message" or self.button):
            raise ValueError("concurrent peers require a text message turn")
        if len({self.session, *(p.session for p in self.peers)}) != len(self.peers) + 1:
            raise ValueError("concurrent messages need independent sessions")
        return self


class Budget(StrictModel):
    max_turns: int = Field(default=12, ge=1, le=100)
    max_model_calls: int = Field(default=30, ge=1, le=200)
    timeout_seconds: float = Field(default=120, gt=0, le=3600)


class TaskInput(StrictModel):
    """Contains normal runtime inputs, never labels, task IDs or grading rules."""
    mode: Literal["command", "dialogue"] = "dialogue"
    fixture_version: Literal["v1"] = "v1"
    fixture: Fixture = Field(default_factory=Fixture)
    identity: Identity = Field(default_factory=Identity)
    initial_state: InitialState = Field(default_factory=InitialState)
    turns: list[Turn] = Field(min_length=1)
    budgets: Budget = Field(default_factory=Budget)
    transport: Literal["agent", "http"] = "agent"
    nlg: bool = False

    @model_validator(mode="after")
    def concurrency_boundary(self):
        if any(t.peers for t in self.turns) and (self.transport != "agent" or self.mode != "dialogue"):
            raise ValueError("concurrent peers use the real Agent dialogue boundary")
        return self


class Checkpoint(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    turn: int = Field(ge=0, description="0 means final turn")
    stage: Stage
    source: Literal["commands", "processed", "tracker", "db", "db_diff", "responses",
                    "text", "actions", "retrieval", "nlg", "transport", "errors"]
    path: str = ""
    op: Literal["equals", "one_of", "contains", "not_contains", "matches", "regex", "count",
                "set_equals", "includes", "not_includes", "exists", "absent"]
    expected: Any = None
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_operator_value(self):
        if self.op == "regex":
            import re
            if not isinstance(self.expected, str):
                raise ValueError("regex expectation must be text")
            re.compile(self.expected)
        if self.op in ("one_of", "set_equals") and not isinstance(self.expected, list):
            raise ValueError("one_of/set_equals expectation must be a list")
        if self.op == "count" and (type(self.expected) is not int or self.expected < 0):
            raise ValueError("count expectation must be a nonnegative integer")
        return self


class ChangeRule(StrictModel):
    table: str
    operations: list[Literal["insert", "update", "delete"]] = Field(min_length=1)
    keys: dict[str, Any] = Field(default_factory=dict)
    fields: list[str] = Field(default_factory=list)
    turns: list[int] = Field(min_length=1)


class Annotation(StrictModel):
    source: Literal["repository_contract", "human"] = "repository_contract"
    rationale: str = Field(min_length=1)
    review_status: Literal["pending", "approved"] = "pending"
    reviewer: str | None = None

    @model_validator(mode="after")
    def honest_review(self):
        if self.review_status == "approved" and (self.source != "human" or not self.reviewer):
            raise ValueError("approved annotations require an identified human reviewer")
        return self

#Task 是整个评测框架的核心顶层模型——它代表一条完整的评测任务，把"给模型喂什么输入、模型做完后怎么判对错、允许产生哪些副作用"这三件事全部打包在一起。


class Task(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1)
    domain: Literal["intent", "slots", "order", "cancel", "postsale", "logistics",
                    "session", "permission", "response", "knowledge"]
    family: str = Field(min_length=1)
    split: Literal["dev", "holdout"]
    priority: Literal["P0", "P1"] = "P1"
    tags: list[str] = Field(min_length=1)
    annotation: Annotation
    inputs: TaskInput
    checkpoints: list[Checkpoint] = Field(min_length=1)
    allowed_side_effects: list[ChangeRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_checkpoints(self):
        ids = [c.id for c in self.checkpoints]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate checkpoint ID")
        if any(c.turn > len(self.inputs.turns) for c in self.checkpoints):
            raise ValueError("checkpoint references a missing turn")
        if any(f.turn > len(self.inputs.turns) for f in self.inputs.fixture.faults):
            raise ValueError("fault references a missing turn")
        if any(m.turn > len(self.inputs.turns) for m in self.inputs.fixture.mutations):
            raise ValueError("mutation references a missing turn")
        if any(number < 1 or number > len(self.inputs.turns) for rule in self.allowed_side_effects for number in rule.turns):
            raise ValueError("side effect rule references a missing turn")
        covered = {c.turn or len(self.inputs.turns) for c in self.checkpoints}
        if covered != set(range(1, len(self.inputs.turns) + 1)):
            raise ValueError("every turn needs at least one checkpoint")
        if self.inputs.mode == "command" and self.inputs.transport != "agent":
            raise ValueError("command mode uses the direct generator/processor boundary")
        return self


class DatasetManifest(StrictModel):
    version: Literal[1]
    tasks_file: str = "tasks.jsonl"
    fixture_file: str = "fixture.json"
    count: int = Field(ge=1)
    domain_counts: dict[str, int]
    split_counts: dict[str, int]


def load_dataset(directory: Path) -> tuple[DatasetManifest, list[Task]]:
    directory = directory.resolve()
    manifest = DatasetManifest.model_validate(yaml.safe_load((directory / "manifest.yml").read_text(encoding="utf-8")))
    def inside(name):
        path = (directory / name).resolve()
        if directory not in path.parents:
            raise ValueError("dataset file must stay inside its version directory")
        return path
    path = inside(manifest.tasks_file)
    tasks = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            tasks.append(Task.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
    if len(tasks) != manifest.count or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("task count mismatch or duplicate task IDs")
    if dict(Counter(t.domain for t in tasks)) != manifest.domain_counts:
        raise ValueError("domain counts do not match manifest")
    if dict(Counter(t.split for t in tasks)) != manifest.split_counts:
        raise ValueError("split counts do not match manifest")
    families: dict[str, str] = {}
    for task in tasks:
        if families.setdefault(task.family, task.split) != task.split:
            raise ValueError(f"scenario family crosses dev/holdout: {task.family}")
    json.loads(inside(manifest.fixture_file).read_text(encoding="utf-8"))
    return manifest, tasks


def dataset_fingerprint(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".yml"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()
