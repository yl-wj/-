"""在远程服务器单卡 GPU（例如 GPU 3）上离线评测 Qwen3.5-9B-v3 (val 85 + test 85 + hard_test_v2 500)。

说明：
- `datasets_hard_test_v2` 前 300 题与 `datasets_hard_test_v1` 逐字一致，单次跑完 500 题即可同时输出
  `hard_v1 (300)` 与 `hard_v2 (500)` 两套成绩单，完全兼容官方 `finetune.pipeline.score()`。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from llamafactory.hparams import DataArguments
from llamafactory.data import get_template_and_fix_tokenizer


def build_input_ids(messages: list[dict], tokenizer, lf_template) -> list[int]:
    system = ""
    convs = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            convs.append({"role": m["role"], "content": m["content"]})
    encoded_prompt, _ = lf_template.encode_oneturn(
        tokenizer,
        convs + [{"role": "assistant", "content": ""}],
        system=system,
    )
    return encoded_prompt


def run_split(name: str, manifest_path: Path, out_dir: Path, model, tokenizer, lf_template, adapter_label: str, max_new_tokens: int):
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    exact = 0
    latencies = []
    mismatches = []

    with pred_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows, 1):
            prompt_ids = build_input_ids(row["messages"][:-1], tokenizer, lf_template)
            if idx == 1:
                tail = tokenizer.decode(prompt_ids[-30:], skip_special_tokens=False)
                print(f"[{name}] sample#1 prompt_tokens={len(prompt_ids)} tail={tail!r}", flush=True)

            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
            attention_mask = torch.ones_like(input_ids)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            ans_ids = gen[0, input_ids.shape[1]:].tolist()
            text = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
            matched = text == row["output"].strip()
            exact += int(matched)
            latencies.append(latency_ms)

            item = {
                "id": row["id"],
                "model": adapter_label,
                "prompt_sha256": row["prompt_sha256"],
                "output": text,
                "latency_ms": round(latency_ms, 2),
                "expected": row["output"],
                "exact_match": matched,
                "error": None,
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()

            if not matched and len(mismatches) < 10:
                mismatches.append({"id": row["id"], "label": row.get("label"), "expected": row["output"], "output": text})
            if idx % 25 == 0 or idx == len(rows):
                print(f"[{name}] {idx}/{len(rows)} exact={exact} ({exact/idx:.2%}) avg_ms={sum(latencies)/len(latencies):.0f}", flush=True)

    summary = {
        "split_name": name,
        "examples": len(rows),
        "trimmed_exact_matches": exact,
        "trimmed_exact_match_rate": round(exact / len(rows), 4),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
        "predictions_path": str(pred_path),
        "first_mismatches": mismatches,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{name}] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/data/models/Qwen/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--adapter", default="finetune/outputs/command-qwen35-9b-qlora-v3")
    parser.add_argument("--out-root", default="finetune/outputs/eval_qwen35_9b_v3_best")
    parser.add_argument("--hard-dataset", default="finetune/artifacts/datasets_hard_test_v2/command_test.manifest.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    print(f"Loading tokenizer & template from {args.adapter} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True, trust_remote_code=False)
    lf_template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="qwen3_5_nothink"))

    print(f"Loading 4-bit NF4 base model from {args.base} ...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base,
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=False,
    )
    print(f"Attaching LoRA adapter from {args.adapter} ...", flush=True)
    model = PeftModel.from_pretrained(base_model, args.adapter, local_files_only=True)
    model.eval()
    print(f"Model ready! GPU alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    splits = [
        ("val", Path("finetune/artifacts/datasets_v3_2724/command_validation.manifest.jsonl")),
        ("test", Path("finetune/artifacts/datasets_v3_2724/command_test.manifest.jsonl")),
        ("hard500", Path(args.hard_dataset)),
    ]
    out_root = Path(args.out_root)
    for name, path in splits:
        if path.exists():
            run_split(name, path, out_root / name, model, tokenizer, lf_template, f"qwen35-9b-v3:{args.adapter}", args.max_new_tokens)
        else:
            print(f"[{name}] SKIP (not found): {path}", flush=True)


if __name__ == "__main__":
    main()
