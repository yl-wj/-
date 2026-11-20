"""从项目根目录执行 python -m harness list / run / compare。"""
#用argparse解析命令行参数，测试每一个suite，既可以指定suite id，也可以指定tag，也可以全部测试
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from harness.context import ROOT
from harness.runner import compare, run
from harness.schema import load_registry


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="客服项目全局 Harness：流程、动作、权限、会话、检索、回复、接口、交付")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "run"):
        command = sub.add_parser(name)
        command.add_argument("--registry", type=Path, default=ROOT / "harness/suites.yml")
        command.add_argument("--profile", choices=("offline", "smoke", "model"), default="offline")
        command.add_argument("--suite", action="append", default=[], help="精确套件 id，可重复")
        command.add_argument("--tag", action="append", default=[], help="多个 tag 按或匹配")
        command.add_argument("--dataset", type=Path, default=ROOT / "harness/datasets/v1")
        command.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
        command.add_argument("--task", action="append", default=[])
        command.add_argument("--domain", action="append", default=[])
        command.add_argument("--limit", type=positive_int)
        if name == "run":
            command.add_argument("--repeat", type=positive_int, help="model 默认 P0 五次，其余三次；offline 默认一次")
            command.add_argument("--output", type=Path)
            command.add_argument("--model-config", type=Path)
            command.add_argument("--max-run-tokens", type=positive_int)
            command.add_argument("--max-run-cost", type=float)
            command.add_argument("--jobs", type=positive_int, default=1, help="独立模型工作进程数；使用总预算时必须为1")
    command = sub.add_parser("validate-dataset")
    command.add_argument("--dataset", type=Path, default=ROOT / "harness/datasets/v1")
    command = sub.add_parser("regrade", help="标签复核后用相同运行输入的原始轨迹重评分；修改输入的任务必须先重跑")
    command.add_argument("--dataset", type=Path, default=ROOT / "harness/datasets/v1")
    command.add_argument("--model-config", type=Path)
    command.add_argument("--source-report", type=Path, action="append", required=True)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("compare")
    command.add_argument("baseline", type=Path)
    command.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "regrade":
            from harness.adapters.llm import ModelConfig
            from harness.model_runner import regrade
            from harness.tasks import load_dataset
            dataset = args.dataset.resolve()
            _, tasks = load_dataset(dataset)
            config = ModelConfig.load((args.model_config or dataset / "model.yml").resolve())
            report = regrade(dataset, tasks, config, args.output.resolve(), args.source_report)
            print(f"Regraded {report['summary']['attempts']} original attempts; new model calls: 0; report: {args.output / 'summary.md'}")
            return 0 if report["summary"]["gate_passed"] else 1
        if args.command == "validate-dataset":
            from harness.tasks import load_dataset, dataset_fingerprint
            manifest, tasks = load_dataset(args.dataset.resolve())
            print(json.dumps({"tasks": len(tasks), "domains": manifest.domain_counts,
                "splits": manifest.split_counts, "sha256": dataset_fingerprint(args.dataset.resolve()),
                "pending_human_review": sum(t.annotation.review_status != "approved" for t in tasks)}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "compare":
            result = compare(json.loads(args.baseline.read_text(encoding="utf-8")),
                             json.loads(args.candidate.read_text(encoding="utf-8")))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["regressions"] or not result["candidate_gate_passed"] else 0
        if args.profile == "model":
            from harness.adapters.llm import ModelConfig
            from harness.model_runner import run_model, select_tasks
            from harness.tasks import load_dataset
            if args.suite or args.tag:
                raise ValueError("model profile uses --task/--domain/--split; offline suites are not model accuracy tasks")
            dataset = args.dataset.resolve()
            _, tasks = load_dataset(dataset)
            tasks = select_tasks(tasks, args.split, args.task, args.domain, args.limit)
            if args.command == "list":
                for task in tasks:
                    print(f"{task.id:20} {task.split:8} {task.inputs.mode:9} {task.priority} {task.title}")
                return 0
            if args.max_run_cost is not None and args.max_run_cost <= 0:
                raise ValueError("--max-run-cost must be positive")
            output = (args.output or ROOT / "harness/reports" / datetime.now(timezone.utc).strftime("model-%Y%m%dT%H%M%S%fZ")).resolve()
            config = ModelConfig.load((args.model_config or dataset / "model.yml").resolve())
            report = asyncio.run(run_model(dataset, tasks, config, output, repeat=args.repeat,
                max_tokens=args.max_run_tokens, max_cost=args.max_run_cost, jobs=args.jobs))
            print(f"Model gate: {'PASS' if report['summary']['gate_passed'] else 'FAIL'}; report: {output / 'summary.md'}")
            return 0 if report["summary"]["gate_passed"] else 1
        if args.task or args.domain or args.limit or args.split != "all":
            raise ValueError("Task selection requires --profile model")
        registry_path = args.registry.resolve()
        registry = load_registry(registry_path)
        unknown = set(args.suite) - {suite.id for suite in registry.suites}
        if unknown:
            raise ValueError(f"不存在的套件：{sorted(unknown)}")
        #profiles: list[Literal["smoke", "offline"]] = Field(min_length=1)
        outside_profile = [suite.id for suite in registry.suites
                           if suite.id in args.suite and args.profile not in suite.profiles]
        if outside_profile:
            raise ValueError(f"套件不属于当前 profile：{outside_profile}")
        suites = [suite for suite in registry.suites if args.profile in suite.profiles
                  and (not args.suite or suite.id in args.suite)
                  and (not args.tag or set(args.tag).intersection(suite.tags))]
        if not suites:
            raise ValueError("没有匹配套件，不能把空跑视为通过")
        if args.command == "list":
            for suite in suites:
                print(f"{suite.id:25} {suite.layer:10} {suite.title}")
            return 0
        output = (args.output or ROOT / "harness/reports" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")).resolve()
        if output.exists():
            raise ValueError("报告目录已存在，请指定新目录")
        report = run(registry_path, args.profile, suites, args.repeat or 1, output)
        summary = report["summary"]
        print(f"Global gate: {'PASS' if summary['gate_passed'] else 'FAIL'}; "
              f"{summary['tests_passed']}/{summary['tests_run']} tests; report: {output / 'summary.md'}")
        return 0 if summary["gate_passed"] else 1
    except Exception as error:
        print(f"Harness error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
