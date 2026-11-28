"""全局套件清单，使用显式入口避免执行业务数据生成脚本。"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    title: str
    layer: Literal["component", "workflow", "interface", "delivery"]
    priority: Literal["P0", "P1"] = "P0"
    runner: Literal["unittest", "node"]
    profiles: list[Literal["smoke", "offline"]] = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    targets: list[str] = Field(min_length=1)
    covers: list[str] = Field(min_length=1)
    min_tests: int = Field(ge=1)
    timeout_seconds: float = Field(default=120, gt=0, le=3600)

    @model_validator(mode="after")
    def valid_targets(self):
        if self.runner == "unittest" and any(
            not target.startswith(("tests.test_", "harness.checks.test_")) for target in self.targets
        ):
            raise ValueError("unittest 入口必须是 tests.test_* 或 harness.checks.test_*")
        if self.runner == "node" and (len(self.targets) != 1 or not self.targets[0].endswith(".test.cjs")):
            raise ValueError("node 入口必须指定一个 .test.cjs 文件")
        return self


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    suites: list[Suite] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [suite.id for suite in self.suites]
        if len(ids) != len(set(ids)):
            raise ValueError("suite id 必须唯一")
        return self


def load_registry(path: Path) -> Registry:
    return Registry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
