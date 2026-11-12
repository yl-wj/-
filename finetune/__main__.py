import argparse
import json
from pathlib import Path
import sys

from .core import HOME
from .pipeline import build, compare, predict, preflight, score, validate
from .seed_catalog import write_seeds
#阅读完毕，主要是定义了7个命令，分别是seed、build、validate、preflight、predict、score、compare，可以在终端运行这些命令来完成不同的任务

def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare and evaluate fine-tuning material; no automatic training")
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("seed")
    seed.add_argument("--overwrite", action="store_true")
    for name in ("build", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--seeds", type=Path, default=HOME / "data/seeds")
        command.add_argument("--output", type=Path, default=HOME / "artifacts/datasets")
        if name == "build":
            command.add_argument("--force", action="store_true")
    command = commands.add_parser("preflight")
    command.add_argument("--dataset", type=Path, default=HOME / "artifacts/datasets")
    command.add_argument("--tokenizer", type=Path, required=True)
    command.add_argument("--cutoff", type=int, default=8192)
    command.add_argument("--config", type=Path)
    command = commands.add_parser("predict", help="Explicitly call your chosen local/remote inference endpoint")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--base-url", required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--api-key-env", default="FINETUNE_API_KEY")
    command.add_argument("--max-calls", type=int, default=500)
    command.add_argument("--timeout", type=int, default=90)
    command = commands.add_parser("score")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--predictions", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("compare")
    command.add_argument("baseline", type=Path)
    command.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "seed":
            result = {"seeds_written": write_seeds(args.overwrite)}
        elif args.command == "build":
            result = build(args.seeds, args.output, args.force)
        elif args.command == "validate":
            result = validate(args.seeds, args.output)
        elif args.command == "preflight":
            result = preflight(args.dataset, args.tokenizer, args.cutoff, args.config)
        elif args.command == "predict":
            result = predict(args.dataset, args.output, args.base_url, args.model, args.api_key_env, args.max_calls, args.timeout)
        elif args.command == "score":
            result = score(args.dataset, args.predictions, args.output)
        elif args.command == "compare":
            result = compare(args.baseline, args.candidate)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("gate_passed") is False or result.get("passed") is False else 0
    except Exception as error:
        print(f"Finetune preparation error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
