"""项目级统一调度：组件、完整业务流程、接口与交付使用同一报告协议。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from harness.context import ROOT, capture
#runner.py 就是第一部分（离线功能回归测评，--profile offline / --profile smoke）的调度与报告引擎，
# 不调用真实大模型、真实 MySQL/Neo4j/Redis 或真实浏览器，专门用来验证整个项目的工程逻辑、业务流程、接口与前端契约本身有没有写坏。
#    TAP = Test Anything Protocol
def parse_tap(output):
    def count(name):
        match = re.search(rf"^# {name} (\d+)\s*$", output, re.MULTILINE)
        return int(match.group(1)) if match else None

    total, passed = count("tests"), count("pass")
    return {
        "tests_run": total or 0, "passed": passed or 0,
        "successful": total is not None and total > 0 and passed == total,
        "tests": [
            {"id": match.group(2), "status": "passed" if match.group(1) == "ok" else "failed"}
            for match in re.finditer(r"^(ok|not ok) \d+ - (.+)$", output, re.MULTILINE)
        ],
    }


def execute_suite(suite, output):
    detail_path = output / "details" / f"{suite.id}.json"
    command = [sys.executable, "-W", "ignore", "-m", "harness.workers.unittest_worker",
               "--result", str(detail_path), *suite.targets]
    if suite.runner == "node":
        node = shutil.which("node")
        target = (ROOT / suite.targets[0]).resolve()
        if ROOT not in target.parents:
            raise ValueError("Node 测评文件必须位于项目目录")
        if not node:
            return {"tests_run": 0, "passed": 0, "successful": False, "tests": [],
                    "error": "NodeNotFound: install Node to run the frontend contract suite", "duration_ms": 0}
        command = [node, "--test", "--test-reporter=tap", str(target)]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "HARNESS_OFFLINE": "1"}
    started = time.perf_counter()
    try:
        process = subprocess.run(
            command, cwd=ROOT, env=environment, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=suite.timeout_seconds,
        )
        (output / "logs" / f"{suite.id}.stdout.log").write_text(process.stdout, encoding="utf-8")
        (output / "logs" / f"{suite.id}.stderr.log").write_text(process.stderr, encoding="utf-8")
        if suite.runner == "node":
            payload = parse_tap(process.stdout)
        elif detail_path.exists():
            payload = json.loads(detail_path.read_text(encoding="utf-8"))
        else:
            payload = {"tests_run": 0, "passed": 0, "successful": False, "tests": [], "error": "WorkerDidNotProduceResult"}
        payload["exit_code"] = process.returncode
        payload["successful"] = (
            payload["successful"] and process.returncode == 0 and payload["tests_run"] >= suite.min_tests
        )
        if payload["tests_run"] < suite.min_tests:
            payload["error"] = f"InsufficientTests: expected >= {suite.min_tests}, got {payload['tests_run']}"
    except subprocess.TimeoutExpired:
        payload = {"tests_run": 0, "passed": 0, "successful": False, "tests": [], "error": "SuiteTimeout"}
    payload["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
    detail_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def summarize(results):
    tests_run = sum(result["tests_run"] for result in results)
    passed = sum(result["passed"] for result in results)
    by_suite = defaultdict(list)
    for result in results:
        by_suite[result["suite_id"]].append(result["successful"])
    return {
        "suite_runs": len(results), "suite_passed": sum(result["successful"] for result in results),
        "tests_run": tests_run, "tests_passed": passed,
        "functional_test_pass_rate": passed / tests_run if tests_run else 0,
        "p0_failed": sum(result["priority"] == "P0" and not result["successful"] for result in results),
        "all_repeats_passed": {name: all(values) for name, values in by_suite.items()},
        "gate_passed": bool(results) and all(result["successful"] for result in results),
    }


def run(registry_path, profile, suites, repeat, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    (output / "details").mkdir()
    report = {"manifest": capture(registry_path, profile, [suite.id for suite in suites], repeat), "results": []}
    for repetition in range(1, repeat + 1):
        repetition_dir = output if repeat == 1 else output / f"repeat-{repetition}"
        if repeat > 1:
            (repetition_dir / "details").mkdir(parents=True)
            (repetition_dir / "logs").mkdir()
        for suite in suites:
            payload = execute_suite(suite, repetition_dir)
            result = {
                "suite_id": suite.id, "title": suite.title, "layer": suite.layer,
                "priority": suite.priority, "repetition": repetition, "covers": suite.covers, **payload,
            }
            report["results"].append(result)
            print(f"[{repetition}/{repeat}] {suite.id}: {'PASS' if payload['successful'] else 'FAIL'} "
                  f"({payload['passed']}/{payload['tests_run']})", flush=True)
    report["summary"] = summarize(report["results"])
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(report, output / "summary.md")
    return report


def write_summary(report, path):
    summary = report["summary"]
    lines = [
        "# 项目全局 Harness 报告", "",
        f"配置：`{report['manifest']['profile']}`；套件 {summary['suite_passed']}/{summary['suite_runs']} 通过；"
        f"测试 {summary['tests_passed']}/{summary['tests_run']} 通过；门禁：{'PASS' if summary['gate_passed'] else 'FAIL'}。", "",
        "这里的通过率是功能回归结果。模型输出使用脚本或 mock，不能据此宣称真实模型准确率或完整项目覆盖率。", "",
        "| 套件 | 层级 | 重复 | 通过/总数 | 结果 | 耗时秒 |", "|---|---|---:|---:|---|---:|",
    ]
    for result in report["results"]:
        lines.append(f"| {result['suite_id']} | {result['layer']} | {result['repetition']} | "
                     f"{result['passed']}/{result['tests_run']} | {'PASS' if result['successful'] else 'FAIL'} | "
                     f"{result['duration_ms']/1000:.2f} |")
    lines.extend(["", "失败明细：", ""])
    failed = False
    for result in report["results"]:
        if result["successful"]:
            continue
        failed = True
        lines.append(f"- {result['suite_id']} #{result['repetition']}: {result.get('error', 'assertion failure')}")
        for test in result["tests"]:
            if test["status"] != "passed":
                lines.append(f"  - `{test['id']}`: {test['status']}")
    if not failed:
        lines.append("无。")
    lines.extend(["", "详细断言与堆栈见 report.json、details/；工作进程输出见 logs/。", "",
                  "本次未调用真实模型、MySQL/Neo4j/Redis，未运行真实浏览器或负载压测。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(baseline, candidate):
    if baseline["manifest"]["profile"] == "model" or candidate["manifest"]["profile"] == "model":
        from harness.model_runner import compare_model
        return compare_model(baseline, candidate)
    for key in ("profile", "selected_suites", "repeat", "registry_sha256"):
        if baseline["manifest"][key] != candidate["manifest"][key]:
            raise ValueError(f"运行范围不一致：{key}")
    old = {(item["suite_id"], item["repetition"]): item for item in baseline["results"]}
    new = {(item["suite_id"], item["repetition"]): item for item in candidate["results"]}
    if old.keys() != new.keys():
        raise ValueError("套件或重复次数不同")
    regressions, improvements = [], []
    for key in old:
        old_tests = {item["id"]: item["status"] for item in old[key]["tests"]}
        new_tests = {item["id"]: item["status"] for item in new[key]["tests"]}
        for test_id, status in old_tests.items():
            if status == "passed" and new_tests.get(test_id) != "passed":
                regressions.append(f"{key[0]}#{key[1]}:{test_id}")
        for test_id, status in new_tests.items():
            if status == "passed" and test_id in old_tests and old_tests[test_id] != "passed":
                improvements.append(f"{key[0]}#{key[1]}:{test_id}")
        if old[key]["successful"] and not new[key]["successful"]:
            regressions.append(f"{key[0]}#{key[1]}:suite_gate")
    return {"regressions": regressions, "improvements": improvements,
            "candidate_gate_passed": candidate["summary"]["gate_passed"]}
