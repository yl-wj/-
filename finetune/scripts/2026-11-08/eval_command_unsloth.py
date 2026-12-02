"""Run local greedy inference on the command validation set; never train or read test data.

Without --run-inference, check data and token lengths only. --adapter selects a
saved adapter; omitting it evaluates the original base model in a separate process.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time


def sha(value):
    return hashlib.sha256(value).hexdigest()


def checked_validation(dataset, split="validation"):
    manifest = json.loads((dataset.parent / "manifest.json").read_text(encoding="utf-8"))
    if dataset.name != f"command_{split}.manifest.jsonl":
        raise ValueError("This script evaluates command_validation.manifest.jsonl only")
    if sha(dataset.read_bytes()) != manifest["artifacts"][dataset.name]:
        raise ValueError("Validation dataset checksum mismatch")
    project = dataset.parents[3]
    for name, expected in manifest["source_fingerprint"]["files"].items():
        if sha((project / name).read_bytes()) != expected:
            raise ValueError(f"Business source changed since dataset generation: {name}")
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != manifest["counts"][f"command_{split}"] or not rows:
        raise ValueError("Unexpected validation sample count")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation IDs")
    for row in rows:
        if row["task"] != "command" or row["split"] != split or row["messages"][-1]["role"] != "assistant":
            raise ValueError(f"Invalid validation record: {row['id']}")
        prompt = row["messages"][:-1]
        prompt_json = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if sha(prompt_json.encode("utf-8")) != row["prompt_sha256"]:
            raise ValueError(f"Prompt checksum mismatch: {row['id']}")
    return rows


def check_prompts(rows, tokenizer, max_length, max_new_tokens):
    lengths = []
    for row in rows:
        messages = row["messages"][:-1]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        wire = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        wire += "<|im_start|>assistant\n"
        if ids != tokenizer.encode(wire, add_special_tokens=False):
            raise ValueError(f"Inference template differs from training: {row['id']}")
        if len(ids) + max_new_tokens > max_length:
            raise ValueError(f"Insufficient context for {row['id']}; refusing to truncate")
        lengths.append(len(ids))
    return max(lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-inference", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model", type=Path, default=Path("/mnt/e/AImodels/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("/mnt/d/Python-Project/llm_customer_service/finetune/artifacts/datasets/command_validation.manifest.jsonl"))
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.max_length, args.max_new_tokens) < 1:
        parser.error("Token limits must be positive")
    if not args.model.is_dir():
        parser.error(f"Base model not found: {args.model}")
    if args.adapter:
        config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if Path(config["base_model_name_or_path"]).resolve() != args.model.resolve():
            raise ValueError("Adapter base-model path differs from --model; inspect adapter_config.json")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.run_inference:
        from unsloth import FastLanguageModel
    from transformers import AutoTokenizer

    rows = checked_validation(args.dataset, args.split)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    longest = check_prompts(rows, tokenizer, args.max_length, args.max_new_tokens)
    print(json.dumps({"validation_examples": len(rows), "longest_prompt_tokens": longest,
                      "mode": "adapter" if args.adapter else "base", "data_preparation_passed": True}, indent=2), flush=True)
    if not args.run_inference:
        print("No model weights loaded. Add --run-inference to generate validation predictions.")
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    tag = "adapter" if args.adapter else "base"
    output = args.output or (args.dataset.parents[1] / "evaluations" /
                            datetime.now().strftime(f"command-validation-{tag}-%Y%m%d-%H%M%S-%f"))
    if output.exists():
        raise ValueError(f"Output exists; use a new directory: {output}")
    load_path = args.adapter or args.model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(load_path), max_seq_length=args.max_length, load_in_4bit=True,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map={"": 0}, local_files_only=True,
    )
    if bool(getattr(model, "peft_config", None)) != bool(args.adapter):
        raise RuntimeError("Loaded model does not match the requested base/adapter mode")
    check_prompts(rows, tokenizer, args.max_length, args.max_new_tokens)
    FastLanguageModel.for_inference(model)
    model.generation_config.max_length = None
    output.mkdir(parents=True, exist_ok=False)
    prediction_path = output / "predictions.jsonl"
    exact, limited, latencies, mismatches = 0, 0, [], []
    with prediction_path.open("x", encoding="utf-8") as file:
        for index, row in enumerate(rows, 1):
            inputs = tokenizer.apply_chat_template(
                row["messages"][:-1], tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True,
            )
            inputs = {name: value.to("cuda") for name, value in inputs.items()}
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                    use_cache=True, eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            latency = (time.perf_counter() - started) * 1000
            answer_ids = generated[0, inputs["input_ids"].shape[-1]:].tolist()
            text = tokenizer.decode(answer_ids, skip_special_tokens=True)
            hit_limit = len(answer_ids) >= args.max_new_tokens and answer_ids[-1] != tokenizer.eos_token_id
            matched = text.strip() == row["output"].strip()
            exact += int(matched)
            limited += int(hit_limit)
            latencies.append(latency)
            item = {"id": row["id"], "model": f"{tag}:{load_path}", "prompt_sha256": row["prompt_sha256"],
                    "output": text, "latency_ms": round(latency, 2), "expected": row["output"],
                    "exact_match": matched, "generation_limit_reached": hit_limit}
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
            file.flush()
            if not matched and len(mismatches) < 5:
                mismatches.append({"id": row["id"], "expected": row["output"], "output": text})
            if index % 10 == 0 or index == len(rows):
                print(f"{tag}: {index}/{len(rows)}; trimmed exact matches: {exact}", flush=True)
    summary = {"mode": tag, "split": args.split, "validation_examples": len(rows), "trimmed_exact_matches": exact,
               "trimmed_exact_match_rate": round(exact / len(rows), 4), "generation_limit_reached": limited,
               "mean_generation_latency_ms": round(sum(latencies) / len(latencies), 2),
               "validation_sha256": sha(args.dataset.read_bytes()),
               "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "load_in_4bit": True},
               "predictions_path": str(prediction_path), "first_mismatches": mismatches,
               "limits": "Exact text matching only; use the project scorer for command-contract scoring."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
