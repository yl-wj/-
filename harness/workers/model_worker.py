"""Isolated model attempt. Input contains runtime context, never task labels."""

import argparse
import asyncio
from dataclasses import asdict
import json
import logging
from pathlib import Path

from harness.adapters.agent import AgentAdapter
from harness.adapters.llm import ModelConfig, Redactor, RunBudget
from harness.tasks import TaskInput
from harness.trace import jsonable

#main() 是"单次评测的独立执行体"：从 --input 读运行时上下文 → 重建任务/模型/预算 → 挂上增量保存钩子 → 构造真实模型客户端跑 adapter.run() → 出错也导出部分 trace → 把脱敏后的 trace + budget 写回 --result。
# 它通过 runtime.json / partial.json / result.json 三个文件与父进程 isolated_attempt 协作，实现进程级隔离和硬超时兜底。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--partial", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    inputs = TaskInput.model_validate(payload["inputs"])
    config = ModelConfig.model_validate(payload["model"])
    budget = RunBudget(**payload["budget"])
    redactor = Redactor(config)
    adapter = AgentAdapter(inputs, Path(payload["fixture"]), None, config, budget)
    def save_partial():
        partial = {"trace_id": adapter.trace.id, "events": adapter.trace.events,
                   "turns": adapter.trace.turns, "model_calls": adapter.trace.model_calls,
                   "run_budget": asdict(budget)}
        args.partial.write_text(json.dumps(redactor(jsonable(partial)), ensure_ascii=False), encoding="utf-8")
    adapter.trace.sink = save_partial
    try:
        role_clients = config.role_clients()
        adapter.client = role_clients["default"]
        adapter.role_clients = role_clients
        trace = asyncio.run(adapter.run())
    except Exception as exc:
        trace = adapter.trace.export()
        trace.update(error=type(exc).__name__ + ": " + str(exc), initial_db={}, final_db={})
    args.result.write_text(json.dumps(redactor({"trace": trace, "budget": asdict(budget)}), ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
