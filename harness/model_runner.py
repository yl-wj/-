"""Dataset-driven model evaluation, reproducible artifacts and per-attempt gates."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from harness.adapters.agent import AgentAdapter
from harness.adapters.llm import ModelConfig, Redactor, RunBudget
from harness.context import ROOT, capture, fingerprint
from harness.graders import grade
from harness.tasks import dataset_fingerprint, load_dataset

#attempt_result 是**"评分结果 + 任务信息 + 命令生成专项统计"的组装器**——它先对 trace 评分，
# 再处理异常兜底、提取真实模型调用回合、抽出命令层的专项断言，最后打包成一条规范的单次尝试结果，交给后续的 summarize 做聚合统计。
def attempt_result(task, attempt, trace, artifact):
    verdict = grade(task, trace)
    if not trace["turns"]:
        cause = next((e for e in trace["events"] if e.get("error") and e["kind"] not in ("turn", "execution_error")), None)
        verdict["first_failure"] = {"id": cause["kind"] if cause else "runtime_unavailable",
            "stage": cause["stage"] if cause else "harness", "turn": (cause["turn"] or 1) if cause else 1,
            "passed": False, "actual": cause.get("error") if cause else trace.get("error")}
    generations = [e for e in trace["events"] if e["kind"] == "llm" and not e.get("injected")
                   and (e.get("input") or {}).get("role") == "command"]
    live_turns = {e["turn"] for e in generations}
    labelled_turns = {c.turn or len(task.inputs.turns) for c in task.checkpoints if c.source == "commands"} & live_turns
    command_checks = [a for a in verdict["assertions"] if a["stage"] == "command_slots" and a["turn"] in labelled_turns]
    return {"task_id": task.id, "domain": task.domain, "priority": task.priority,
            "mode": task.inputs.mode, "attempt": attempt, "artifact": artifact,
            "live_command_calls": len(generations), "live_command_turns": sorted(live_turns),
            "command_assertions": command_checks, "checkpoint_ids": [c.id for c in task.checkpoints], **verdict}

#isolated_attempt = "用一个带硬超时的独立子进程跑一次评测，成功就返回完整 trace，
# 失败/超时就从 partial 里抢救出部分 trace，并统一把进行中的事件标记为 error"，从而实现对模型执行的全方位隔离和兜底。
def isolated_attempt(inputs, dataset, config, budget, redactor):
    """A hard wall-clock timeout also contains swallowed errors and blocked sync code."""
    from harness.context import ROOT
    with tempfile.TemporaryDirectory(prefix="harness-attempt-") as directory:
        directory = Path(directory).resolve()
        runtime = directory / "runtime.json"
        result_file, partial_file = directory / "result.json", directory / "partial.json"
        runtime.write_text(json.dumps({"inputs": inputs.model_dump(), "model": config.model_dump(),
            "budget": asdict(budget), "fixture": str((dataset / "fixture.json").resolve())}, ensure_ascii=False), encoding="utf-8")
        command = [sys.executable, "-m", "harness.workers.model_worker", "--input", str(runtime),
                   "--result", str(result_file), "--partial", str(partial_file)]
        try:
            process = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=inputs.budgets.timeout_seconds + 15)
            if process.returncode == 0 and result_file.is_file():
                result = json.loads(result_file.read_text(encoding="utf-8"))
                for name, value in result["budget"].items():
                    setattr(budget, name, value)
                return result["trace"]
            error = "ModelWorkerFailed: " + redactor(process.stderr[-3000:])
        except subprocess.TimeoutExpired:
            error = "ModelWorkerTimeout: task_time_budget"
        try:
            trace = json.loads(partial_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            trace = {"trace_id": None, "events": [], "turns": [], "model_calls": 0}
        partial_budget = trace.pop("run_budget", None)
        if partial_budget:
            for name, value in partial_budget.items():
                setattr(budget, name, value)
        # Unknown consumption on an interrupted request cannot be treated as zero.
        budget.missing_usage += 1
        budget.missing_cost += 1
        if budget.max_tokens is not None or budget.max_cost is not None:
            budget.blocked = "usage_unknown_after_worker_timeout"
        for event in trace["events"]:
            event.pop("_start", None)
            if event["status"] == "running":
                event.update(status="error", error=error)
        trace.update(error=error, initial_db={}, final_db={})
        return trace

#根据"数据集划分（split）、任务 ID、业务域（domain）、数量上限"这几个条件，从全部任务里筛选出要评测的任务子集，并且在筛选过程中做严格的合法性校验。
def select_tasks(tasks, split="all", ids=(), domains=(), limit=None):
    unknown = set(ids) - {t.id for t in tasks}
    if unknown:
        raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    unknown_domains = set(domains) - {t.domain for t in tasks}
    if unknown_domains:
        raise ValueError(f"Unknown domains: {sorted(unknown_domains)}")
    selected = [t for t in tasks if (split == "all" or t.split == split)
                and (not ids or t.id in ids) and (not domains or t.domain in domains)]
    if set(ids) - {t.id for t in selected}:
        raise ValueError("Requested task excluded by split/domain filter")
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("Empty task selection cannot pass")
    return selected

#把一批"单次尝试结果"（就是前面 attempt_result 返回的那些记录）聚合成一份完整的评测总结报告，
# 计算通过率、稳定性、NLU 准确率、成本消耗、门禁是否通过等各类指标。
def summarize(results, tasks, repetitions, budget):
    by_task = defaultdict(list)
    by_domain = defaultdict(list)
    by_mode = defaultdict(list)
    layers = Counter()
    for result in results:
        by_task[result["task_id"]].append(result)
        by_domain[result["domain"]].append(result)
        by_mode[result["mode"]].append(result)
        if result["first_failure"]:
            layers[result["first_failure"]["stage"]] += 1
    def stats(values):
        return {"attempts": len(values), "passed": sum(r["passed"] for r in values),
                "pass_rate": sum(r["passed"] for r in values) / len(values) if values else None}
    expected = sum(repetitions.values())
    complete = len(results) == expected and all(len(by_task[t.id]) == repetitions[t.id] for t in tasks)
    stable = {t.id: len(by_task[t.id]) == repetitions[t.id] and all(r["passed"] for r in by_task[t.id]) for t in tasks}
    task_map = {task.id: task for task in tasks}
    nlu = [r for r in results if r["live_command_calls"] and r["command_assertions"] and any(
        c.source == "commands" and (c.turn or len(task_map[r["task_id"]].inputs.turns)) in r.get("live_command_turns", [])
        for c in task_map[r["task_id"]].checkpoints)]
    nlu_correct = sum(all(a["passed"] for a in r["command_assertions"]) for r in nlu)
    intent_totals, intent_correct = Counter(), Counter()
    slot_total = slot_correct = 0
    for result in nlu:
        authored = {a["id"]: a["passed"] for a in result["assertions"]}
        for checkpoint in task_map[result["task_id"]].checkpoints:
            if (checkpoint.turn or len(task_map[result["task_id"]].inputs.turns)) not in result.get("live_command_turns", []):
                continue
            if checkpoint.source != "commands" or checkpoint.op != "equals" or not isinstance(checkpoint.expected, list):
                continue
            for expected_command in checkpoint.expected:
                if expected_command.get("command") == "set_slot":
                    slot_total += 1
                    slot_correct += bool(authored.get(checkpoint.id))
                else:
                    label = expected_command.get("flow") or expected_command.get("command")
                    intent_totals[label] += 1
                    intent_correct[label] += bool(authored.get(checkpoint.id))
    sufficient = all(repetitions[t.id] >= (5 if t.priority == "P0" else 3) for t in tasks)
    pending_review = [t.id for t in tasks if t.annotation.review_status != "approved"]
    gate = bool(results) and complete and sufficient and all(r["passed"] for r in results)
    return {**stats(results), "tasks": len(tasks), "expected_attempts": expected,
            "execution_complete": complete, "repetitions_sufficient": sufficient,
            "unexecuted": [t.id for t in tasks if len(by_task[t.id]) < repetitions[t.id]],
            "tasks_all_attempts_passed": sum(stable.values()),
            "all_attempts_pass_rate": sum(stable.values()) / len(tasks), "task_stability": stable,
            "by_domain": {k: stats(v) for k, v in by_domain.items()},
            "by_mode": {k: stats(v) for k, v in by_mode.items()},
            "first_failure_layers": dict(layers), "p0_failed": sum(r["priority"] == "P0" and not r["passed"] for r in results),
            "nlu": {"eligible_attempts": len(nlu), "correct": nlu_correct,
                    "accuracy": nlu_correct / len(nlu) if nlu else None,
                    "intent_recall": {key: {"samples": count, "correct": intent_correct[key],
                        "recall": intent_correct[key] / count} for key, count in intent_totals.items()},
                    "slots": {"samples": slot_total, "correct": slot_correct,
                        "accuracy": slot_correct / slot_total if slot_total else None},
                    "definition": "Only authored command labels on turns with real, uninjected command calls, including their parse checks; excludes unlabelled business turns and scripted/fault outputs"},
            "usage": {"model_calls": budget.calls, "input_output_tokens_known": budget.tokens,
                      "input_tokens_known": budget.input_tokens, "output_tokens_known": budget.output_tokens,
                      "total_tokens": budget.tokens if budget.missing_usage == 0 and budget.calls else None,
                      "missing_usage_calls": budget.missing_usage, "cost_known": budget.cost,
                      "cost": budget.cost if not budget.missing_cost and budget.calls else None,
                      "missing_cost_calls": budget.missing_cost,
                      "budget_error": budget.blocked},
            "pending_human_review": pending_review, "gate_passed": gate,
            "release_ready": gate and not pending_review}

#把上面json结构的评测总结报告转换为markdown格式的报告
def write_summary(report, path):
    summary = report["summary"]
    model_info = report["manifest"]["model"]
    model_label = f"{model_info['provider']}/{model_info['model']}"
    role_labels = [f"{role}={cfg['provider']}/{cfg['model']}" for role, cfg in (model_info.get("roles") or {}).items()]
    if role_labels:
        model_label += f" ({', '.join(role_labels)})"
    lines = ["# 阶段 B：真实模型任务评测", "",
        f"模型：`{model_label}`；"
        f"任务 {summary['tasks']}；尝试 {summary['passed']}/{summary['attempts']} 通过；"
        f"重复门禁：{'PASS' if summary['gate_passed'] else 'FAIL'}。", "",
        f"每次均通过的任务：{summary['tasks_all_attempts_passed']}/{summary['tasks']}；"
        f"重复次数达标：{summary['repetitions_sufficient']}；待人工复核标签：{len(summary['pending_human_review'])}。", "",
        "命令层和多轮任务分别报告；故障注入不进入真实 NLU 指标。SQLite 和合成图证据不代表真服务集成。", "",
        "| 主归属 | 通过/尝试 | 通过率 |", "|---|---:|---:|"]
    for domain, stats in summary["by_domain"].items():
        lines.append(f"| {domain} | {stats['passed']}/{stats['attempts']} | {stats['pass_rate']:.2%} |")
    lines.extend(["", "失败定位：", ""])
    for result in report["results"]:
        if result["passed"]:
            continue
        failure = result["first_failure"] or {}
        lines.append(f"- `{result['task_id']}#{result['attempt']}`：第 {failure.get('turn')} 轮，"
                     f"`{failure.get('stage')}` / `{failure.get('id')}`；详见 `{result['artifact']}`。")
    lines.extend(["", "每次的输入、原始模型输出、usage、阶段轨迹、数据库快照和全部评分断言保存在 attempts/。",
        "未返回的用量保留 null；价格由运行配置显式提供；环境变量凭据不会写入产物。", "",
        "标签完成业务人工复核、规定重复全部通过后，release_ready 才能为 true。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_model(dataset, tasks, config, output, *, repeat=None, max_tokens=None, max_cost=None, client=None, role_clients=None, jobs=1):
    if jobs < 1 or jobs > 16:#jobs是并发数，默认16
        raise ValueError("jobs must be between 1 and 16")
    if jobs > 1 and (client is not None or role_clients is not None or max_tokens is not None or max_cost is not None):
        raise ValueError("Concurrent attempts require isolated live workers without a shared run spending cap; use --jobs 1 with run budgets")
    all_configs = [config, *config.roles.values()]
    if max_cost is not None and any(c.input_price_per_million is None or c.output_price_per_million is None for c in all_configs):
        raise ValueError("Cost budget requires explicit input/output prices in the model config")
    output.mkdir(parents=True, exist_ok=False)
    (output / "attempts").mkdir()
    redactor = Redactor(config)
    budget = RunBudget(max_tokens=max_tokens, max_cost=max_cost)
    repetitions = {t.id: repeat if repeat is not None else 5 if t.priority == "P0" else 3 for t in tasks}
    manifest = capture(dataset / "manifest.yml", "model", [t.id for t in tasks], repeat)
    manifest.update(dataset_sha256=dataset_fingerprint(dataset), model=config.public(), jobs=jobs,
                    fixture_sha256=fingerprint(dataset / "fixture.json"),
                    repetitions=repetitions, model_mode="live; cache disabled; independent runtime/labels",
                    database_mode="rebuilt synthetic SQLite per attempt; synthetic graph evidence; no live service integration",
                    clock="2026-11-11T12:00:00+08:00", annotation_status="pending human review unless explicitly approved")
    report = {"manifest": manifest, "results": []}
    # Library logging contains customer prompts/provider errors; artifacts are redacted centrally.
    # Keep progress explicit and do not stream raw library logs containing environment secrets.
    with ExitStack() as stack:
        from unittest.mock import patch
        stack.enter_context(patch.object(logging.root, "handlers", [logging.NullHandler()]))
        stack.enter_context(patch.object(logging.root, "level", logging.CRITICAL + 1))
        semaphore = asyncio.Semaphore(jobs)
        async def execute(task, attempt):
            async with semaphore:
                runtime_input = task.inputs.model_copy(deep=True)
                attempt_budget = budget if jobs == 1 else RunBudget()
                adapter = AgentAdapter(runtime_input, dataset / "fixture.json", client, config, attempt_budget, role_clients=role_clients)
                try:
                    attempt_budget.check()
                    if client is None and role_clients is None:
                        #直接调用大模型
                        trace = await asyncio.to_thread(isolated_attempt, runtime_input, dataset, config, attempt_budget, redactor)
                    else:
                        # In-process dependency injection exists for harness tests only.
                        #只做简单测试，不包含服务调用，不调用大模型
                        trace = await adapter.run()
                except Exception as exc:
                    trace = adapter.trace.export()
                    trace.update(error=type(exc).__name__ + ": " + str(exc), initial_db={}, final_db={})
                if jobs > 1:
                    for name in ("calls", "tokens", "cost", "missing_usage", "input_tokens", "output_tokens", "missing_cost"):
                        setattr(budget, name, getattr(budget, name) + getattr(attempt_budget, name))
                artifact = f"attempts/{task.id}-{attempt}.json"
                result = attempt_result(task, attempt, trace, artifact)
                payload = {"runtime_input": runtime_input.model_dump(), "trace": trace, "result": result}
                (output / artifact).write_text(json.dumps(redactor(payload), ensure_ascii=False, indent=2), encoding="utf-8")
                report["results"].append(redactor(result))
                with (output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(redactor(result), ensure_ascii=False) + "\n")
                print(f"{task.id} [{attempt}/{repetitions[task.id]}] {'PASS' if result['passed'] else 'FAIL'}"
                      f"{(' / ' + result['first_failure']['stage']) if result['first_failure'] else ''}", flush=True)
                # Persist each completed attempt, so a cancelled run is inspectable and never appears complete.
                report["summary"] = summarize(report["results"], tasks, repetitions, budget)
                (output / "report.json").write_text(json.dumps(redactor(report), ensure_ascii=False, indent=2), encoding="utf-8")
        await asyncio.gather(*(execute(task, attempt) for task in tasks for attempt in range(1, repetitions[task.id] + 1)))
    positions = {task.id: index for index, task in enumerate(tasks)}
    report["results"].sort(key=lambda r: (positions[r["task_id"]], r["attempt"]))
    report["summary"] = summarize(report["results"], tasks, repetitions, budget)
    report["manifest"]["source_changed_during_run"] = [name for name, digest in manifest["source_sha256"].items()
        if not (ROOT / name).is_file() or fingerprint(ROOT / name) != digest]
    report["manifest"]["dataset_changed_during_run"] = dataset_fingerprint(dataset) != manifest["dataset_sha256"]
    if report["manifest"]["source_changed_during_run"] or report["manifest"]["dataset_changed_during_run"]:
        report["summary"].update(gate_passed=False, release_ready=False)
    (output / "report.json").write_text(json.dumps(redactor(report), ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(redactor(report), output / "summary.md")
    return report


def regrade(dataset, tasks, config, output, source_reports):
    """Regrade original independent attempts after label review, never select by verdict.

    Runtime inputs, execution component hashes, fixture, dependencies and model must match.
    Changed inputs must first be rerun. Duplicate matching attempts are rejected rather
    than choosing a successful measurement. This establishes a new dataset baseline.
    """
    from harness.graders.checkpoints import canonical
    from harness.tasks import TaskInput
    #完整快照 manifest、脱敏模型 public_model、白名单筛选出的执行组件哈希 expected_sources、以及数据集 fixture 哈希 fixture_hash。
    # 它们随后被用来和旧报告逐项比对，
    # 确保"不重跑模型、只重评分"时，代码、依赖、fixture、模型都没变过。
    manifest = capture(dataset / "manifest.yml", "model", [t.id for t in tasks], None)
    public_model = config.public()
    prefixes = ("wj_ai/", "ecs_demo/actions/", "ecs_demo/addons/", "ecs_demo/data/flows/", "ecs_demo/domain/", "harness/adapters/")
    exact = {"harness/trace.py", "harness/tasks.py", "harness/workers/model_worker.py",
             "harness/datasets/v1/fixture.json", "requirements-wj.txt", "pyproject.toml", "setup.py"}
    expected_sources = {k: v for k, v in manifest["source_sha256"].items() if k.startswith(prefixes) or k in exact}
    fixture_hash = fingerprint(dataset / "fixture.json")
    try:
        fixture_key = (dataset / "fixture.json").resolve().relative_to(ROOT).as_posix()
    except ValueError:
        fixture_key = None
    repetitions = {t.id: 5 if t.priority == "P0" else 3 for t in tasks}
    task_map = {t.id: t for t in tasks}
    matched, origins, excluded = {}, [], []
    mode, jobs = None, None
    for source_path in source_reports:
        source_path = source_path.resolve()
        source = json.loads(source_path.read_text(encoding="utf-8"))
        old = source["manifest"]
        if old.get("profile") != "model" or old.get("model") != public_model:
            raise ValueError("Regrading requires the same live model configuration")
        if not source["summary"].get("execution_complete"):
            raise ValueError("Regrading requires completed source reports; incomplete attempts must be rerun")
        if old.get("packages") != manifest["packages"]:
            raise ValueError("Regrading dependency versions differ")
        if (old.get("fixture_sha256") or old["source_sha256"].get(fixture_key)) != fixture_hash:
            raise ValueError("Regrading fixture fingerprint differs")
        if any(old["source_sha256"].get(k) != v for k, v in expected_sources.items()):
            raise ValueError("Regrading execution component or fixture fingerprint differs")
        if mode is not None and (mode != old["database_mode"] or jobs != old.get("jobs")):
            raise ValueError("Regrading sources must use the same database mode and parallelism")
        mode, jobs = old["database_mode"], old.get("jobs")
        origins.append({"report": str(source_path), "sha256": fingerprint(source_path),
                        "dataset_sha256": old["dataset_sha256"], "source_sha256": old["source_sha256"]})
        for result in source["results"]:
            task = task_map.get(result["task_id"])
            if task is None:
                continue
            key = (task.id, result["attempt"])
            if not 1 <= key[1] <= repetitions[task.id]:
                raise ValueError("Unexpected source repetition; cannot drop extra measurements")
            artifact = (source_path.parent / result["artifact"]).resolve()
            if source_path.parent not in artifact.parents:
                raise ValueError("Source artifact must be inside its report directory")
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            original_input = TaskInput.model_validate(payload["runtime_input"])
            if canonical(original_input.model_dump()) != canonical(task.inputs.model_dump()):
                excluded.append({"task_id": task.id, "attempt": key[1], "reason": "runtime_input_changed", "report": str(source_path)})
                continue
            if key in matched:
                raise ValueError(f"Duplicate matching source attempt: {task.id}#{key[1]}; cannot choose the best output")
            matched[key] = (payload["trace"], str(artifact))
    required = {(t.id, n) for t in tasks for n in range(1, repetitions[t.id] + 1)}
    if matched.keys() != required:
        missing = sorted(required - matched.keys())
        raise ValueError(f"Missing matching measurements; rerun changed inputs first: {missing[:20]}")
    trace_ids = [trace.get("trace_id") for trace, _ in matched.values() if trace.get("trace_id")]
    if len(trace_ids) != len(set(trace_ids)):
        raise ValueError("A trace was reused as multiple independent attempts")
    output.mkdir(parents=True, exist_ok=False)
    (output / "attempts").mkdir()
    redactor, budget = Redactor(config), RunBudget()
    report = {"manifest": manifest, "results": []}
    manifest.update(dataset_sha256=dataset_fingerprint(dataset), model=public_model, repetitions=repetitions,
        fixture_sha256=fixture_hash,
        database_mode=mode, jobs=jobs, clock="2026-11-11T12:00:00+08:00", model_mode="regraded original independent live measurements; no new API calls",
        measurement_sources=origins, excluded_measurements=excluded, source_changed_during_run=[], dataset_changed_during_run=False)
    for task in tasks:
        for number in range(1, repetitions[task.id] + 1):
            trace, origin = matched[(task.id, number)]
            artifact = f"attempts/{task.id}-{number}.json"
            result = attempt_result(task, number, trace, artifact)
            result["measurement_origin"] = origin
            report["results"].append(result)
            (output / artifact).write_text(json.dumps(redactor({"runtime_input": task.inputs.model_dump(),
                "trace": trace, "result": result, "measurement_origin": origin}), ensure_ascii=False, indent=2), encoding="utf-8")
            for event in trace["events"]:
                if event["kind"] != "llm" or event.get("injected"):
                    continue
                budget.calls += 1
                data = event.get("output") or {}
                usage = data.get("usage") or {}
                a, b = usage.get("input_tokens"), usage.get("output_tokens")
                total = usage.get("total_tokens")
                if total is None and a is not None and b is not None:
                    total = a + b
                budget.tokens += total or 0
                budget.input_tokens += a or 0
                budget.output_tokens += b or 0
                budget.missing_usage += int(a is None or b is None)
                budget.missing_cost += int(data.get("cost") is None)
                budget.cost += data.get("cost") or 0
    report["summary"] = summarize(report["results"], tasks, repetitions, budget)
    report["summary"]["new_model_calls"] = 0
    (output / "report.json").write_text(json.dumps(redactor(report), ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "attempts.jsonl").write_text("".join(json.dumps(redactor(r), ensure_ascii=False) + "\n" for r in report["results"]), encoding="utf-8")
    write_summary(redactor(report), output / "summary.md")
    return report


def compare_model(baseline, candidate):
    for report in (baseline, candidate):
        if report["manifest"].get("source_changed_during_run") or report["manifest"].get("dataset_changed_during_run"):
            raise ValueError("Cannot compare a run whose source/dataset changed during execution")
    for key in ("profile", "selected_suites", "dataset_sha256", "repetitions", "database_mode", "jobs"):
        if baseline["manifest"].get(key) != candidate["manifest"].get(key):
            raise ValueError(f"Model evaluation scope differs: {key}")
    old = {(r["task_id"], r["attempt"]): r for r in baseline["results"]}
    new = {(r["task_id"], r["attempt"]): r for r in candidate["results"]}
    if old.keys() != new.keys():
        raise ValueError("Task/attempt scope differs")
    regressions, improvements = [], []
    for key in old:
        previous = {a["id"]: a["passed"] for a in old[key]["assertions"]}
        current = {a["id"]: a["passed"] for a in new[key]["assertions"]}
        # Only stable authored checkpoint IDs enter comparison; span sequence IDs can change.
        authored_ids = old[key].get("checkpoint_ids", [name for name in previous if name.startswith("check_")])
        for assertion in authored_ids:
            if previous[assertion] and not current.get(assertion):
                regressions.append(f"{key[0]}#{key[1]}:{assertion}")
            elif not previous[assertion] and current.get(assertion):
                improvements.append(f"{key[0]}#{key[1]}:{assertion}")
        if old[key]["passed"] and not new[key]["passed"]:
            regressions.append(f"{key[0]}#{key[1]}:task_gate")
    return {"regressions": regressions, "improvements": improvements,
            "candidate_gate_passed": candidate["summary"]["gate_passed"]}
