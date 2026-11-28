"""Tokenizer-only preflight; executable in the separate training environment.

python finetune/tokencheck.py --dataset ... --tokenizer /local/model --config ...
No project imports, model weights, network access or automatic truncation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


def check(dataset: Path, tokenizer_path: Path, cutoff=8192, config: Path | None = None, *, tokenizer=None):
    if not tokenizer_path.is_dir():
        raise ValueError("--tokenizer must be a local directory; no automatic download")
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True, trust_remote_code=False)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    paths = sorted(dataset.glob("*.manifest.jsonl"))
    if not paths:
        raise ValueError("No rendered manifest datasets")
    lengths, too_long = [], []
    for path in paths:
        if manifest["artifacts"].get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Dataset checksum mismatch: {path.name}")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            messages = row["messages"]
            full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
            prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
            # Exact serialization used by the pinned qwen3_nothink template.
            wire = "".join(f"<|im_start|>{item['role']}\n{item['content']}<|im_end|>\n" for item in messages)
            if full != tokenizer.encode(wire, add_special_tokens=False):
                raise ValueError(f"Tokenizer differs from pinned qwen3_nothink serialization: {row['id']}")
            if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError(f"Chat template/completion boundary mismatch: {row['id']}")
            lengths.append(len(full))
            if len(full) > cutoff:
                too_long.append(row["id"])
    if config:
        import yaml
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        if settings.get("template") != "qwen3_nothink" or settings.get("train_on_prompt") is not False:
            raise ValueError("Unexpected template or prompt loss configuration")
        if settings.get("cutoff_len") != cutoff or settings.get("packing") is not False:
            raise ValueError("cutoff differs or packing is enabled")
        if "_test" in str(settings.get("dataset", "")) or "_test" in str(settings.get("eval_dataset", "")):
            raise ValueError("Test data must not enter training/checkpoint selection")
    result = {"passed": not too_long, "examples": len(lengths), "max_tokens": max(lengths),
              "p50_tokens": statistics.median(lengths), "cutoff": cutoff, "too_long_ids": too_long,
              "weight_loading": False, "python": sys.version.split()[0]}
    if too_long:
        raise ValueError(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cutoff", type=int, default=8192)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.dataset, args.tokenizer, args.cutoff, args.config), ensure_ascii=False, indent=2))
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
