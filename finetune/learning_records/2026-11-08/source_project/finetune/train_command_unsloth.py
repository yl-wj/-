"""Qwen3-4B command-only QLoRA smoke run. Training requires --run-training.

Run inside the existing Ubuntu virtual environment. No dependency installation,
model download, business service calls, weight merging, or test-set evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def checked_rows(dataset_dir):
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    project_root = dataset_dir.parents[2]
    for name, expected in manifest["source_fingerprint"]["files"].items():
        if digest(project_root / name) != expected:
            raise ValueError(f"Business source changed; synchronize datasets first: {name}")
    result, groups = {}, {}
    for split in ("train", "validation"):
        name = f"command_{split}"
        for suffix in (".jsonl", ".manifest.jsonl"):
            filename = name + suffix
            if digest(dataset_dir / filename) != manifest["artifacts"][filename]:
                raise ValueError(f"Dataset checksum mismatch: {filename}")
        rows = read_jsonl(dataset_dir / (name + ".jsonl"))
        details = read_jsonl(dataset_dir / (name + ".manifest.jsonl"))
        if len(rows) != len(details) or len(rows) != manifest["counts"][name] or not rows:
            raise ValueError(f"Invalid sample count: {name}")
        for row, detail in zip(rows, details):
            if detail["task"] != "command" or detail["split"] != split or row["messages"] != detail["messages"]:
                raise ValueError(f"Dataset metadata mismatch: {name}")
        result[split] = rows
        groups[split] = {r["group_id"] for r in details}
    if groups["train"] & groups["validation"]:
        raise ValueError("Training and validation groups overlap")
    return result, digest(dataset_dir / "manifest.json")


def encode_rows(rows, tokenizer, max_length):
    prepared, lengths, answer_lengths = [], [], []
    for index, row in enumerate(rows):
        messages = row["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
            raise ValueError(f"Missing final assistant answer: row {index}")
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, return_dict=False,
        )
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        wire = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if ids != tokenizer.encode(wire, add_special_tokens=False):
            raise ValueError(f"Unexpected chat serialization: row {index}")
        if ids[:len(prefix)] != prefix or len(prefix) >= len(ids):
            raise ValueError(f"Assistant-answer boundary mismatch: row {index}")
        if len(ids) > max_length:
            raise ValueError(f"Row {index}: {len(ids)} tokens exceeds {max_length}; refusing to truncate")
        # Only the final answer and its end-of-turn tokens contribute to loss.
        labels = [-100] * len(prefix) + ids[len(prefix):]
        prepared.append({"input_ids": ids, "labels": labels})
        lengths.append(len(ids))
        answer_lengths.append(len(ids) - len(prefix))
    return prepared, {
        "examples": len(prepared), "max_tokens": max(lengths),
        "median_tokens": statistics.median(lengths),
        "min_supervised_tokens": min(answer_lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-training", action="store_true", help="Explicitly start GPU training")
    parser.add_argument("--model", type=Path, default=Path("/mnt/e/AImodels/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--dataset", type=Path, default=Path("/mnt/d/Python-Project/llm_customer_service/finetune/artifacts/datasets"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--max-steps", type=int, default=20, help="Number of optimizer updates")
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()
    if min(args.max_length, args.max_steps, args.gradient_accumulation, args.rank) < 1 or args.learning_rate <= 0:
        parser.error("Numeric training settings must be positive")
    if not args.model.is_dir():
        parser.error(f"Local model directory not found: {args.model}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.run_training:
        # Unsloth must patch Transformers before any Transformers import.
        from unsloth import FastLanguageModel
    from transformers import AutoTokenizer

    rows, manifest_hash = checked_rows(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    train_data, train_summary = encode_rows(rows["train"], tokenizer, args.max_length)
    _, validation_summary = encode_rows(rows["validation"], tokenizer, args.max_length)
    summary = {
        "train": train_summary, "validation": validation_summary,
        "max_length": args.max_length, "max_steps": args.max_steps,
        "batch_size": 1, "gradient_accumulation": args.gradient_accumulation,
        "lora_rank": args.rank, "learning_rate": args.learning_rate,
        "loss": "final_assistant_answer_only", "packing": False,
        "manifest_sha256": manifest_hash,
        "continued_adapter": str(args.adapter) if args.adapter else None,
        "versions": {p: installed_version(p) for p in ("unsloth", "torch", "transformers", "trl", "datasets", "peft")},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not args.run_training:
        print("Preparation passed. No model weights loaded. Add --run-training to begin the 20-step default run.")
        return

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to train on CPU")
    output = args.output or (Path.home() / "qwen-finetune" / "runs" / datetime.now().strftime("command-smoke-%Y%m%d-%H%M%S-%f"))
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {output}")
    print(f"GPU: {torch.cuda.get_device_name(0)}; output: {output}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter or args.model), max_seq_length=args.max_length,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        load_in_4bit=True, device_map={"": 0}, local_files_only=True,
    )
    # Check the tokenizer actually returned by the model loader as well.
    train_data, _ = encode_rows(rows["train"], tokenizer, args.max_length)
    if not args.adapter:
        model = FastLanguageModel.get_peft_model(
            model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", use_gradient_checkpointing="unsloth", random_state=42,
        )
    FastLanguageModel.for_training(model)
    model.config.use_cache = False
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.print_trainable_parameters()
    use_bf16 = torch.cuda.is_bf16_supported()
    config = SFTConfig(
        output_dir=str(output), per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        max_steps=args.max_steps, learning_rate=args.learning_rate,
        warmup_steps=min(2, args.max_steps), lr_scheduler_type="linear",
        optim="adamw_8bit", weight_decay=0.01,
        bf16=use_bf16, fp16=not use_bf16,
        gradient_checkpointing=True,
        max_length=args.max_length, packing=False, padding_free=False,
        # Labels are built and checked above; preserve them unchanged.
        dataset_kwargs={"skip_prepare_dataset": True},
        completion_only_loss=False, assistant_only_loss=False,
        logging_steps=1, report_to="none", save_strategy="steps", save_steps=34, save_total_limit=3, eval_strategy="no",
        dataloader_num_workers=0, dataloader_pin_memory=False,
        seed=42, data_seed=42,
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, args=config,
        train_dataset=Dataset.from_list(train_data),
        data_collator=DataCollatorForLanguageModeling(
            pad_token_id=tokenizer.pad_token_id, padding_free=False, pad_to_multiple_of=8,
        ),
    )
    # Verify trainer preparation did not replace answer-only labels.
    for index, expected in enumerate(train_data):
        actual = trainer.train_dataset[index]
        if actual["input_ids"] != expected["input_ids"] or actual["labels"] != expected["labels"]:
            raise ValueError(f"Trainer changed the checked tokens or labels: row {index}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    adapter_dir = output / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    trainer.save_state()
    metrics = dict(result.metrics)
    metrics.update({
        "optimizer_steps": trainer.state.global_step,
        "pytorch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "pytorch_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "adapter_dir": str(adapter_dir),
    })
    (output / "smoke_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print("Smoke run complete. Adapter saved; test set was not read. This is not a quality evaluation.")


if __name__ == "__main__":
    main()
