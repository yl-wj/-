"""Loopback-only, serialized OpenAI-compatible inference server for Qwen3.5-9B-v2 (checkpoint-81).

仅监听 127.0.0.1:8765，100% 纯离线复用服务器已有只读基座与 checkpoint-81 LoRA，
严格使用与训练完全一致的 LLaMA-Factory `qwen3_5_nothink` 模板，供本地 `harness` 通过
`ssh -L 8765:127.0.0.1:8765` 隧道调用。
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/data/models/Qwen/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--adapter", default="finetune/outputs/command-qwen35-9b-qlora-v2/checkpoint-81")
    parser.add_argument("--model-id", default="customer-command-qwen35-9b-v2")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-context", type=int, default=4096)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    adapter_dir = Path(args.adapter)
    adapter_hash = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    print(f"Loading tokenizer & qwen3_5_nothink template from {adapter_dir} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=True, trust_remote_code=False)
    lf_template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="qwen3_5_nothink"))

    print(f"Loading 4-bit NF4 base from {args.base} ...", flush=True)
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
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True)
    model.eval()
    print(f"Model ready on {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    lock = threading.Lock()
    state = {"completed": 0, "total_ms": 0.0}
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def send_json(self, status: int, data: dict):
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                avg_ms = round(state["total_ms"] / state["completed"], 1) if state["completed"] else 0.0
                self.send_json(200, {
                    "status": "ok",
                    "model": args.model_id,
                    "adapter_sha256": adapter_hash,
                    "completed_requests": state["completed"],
                    "avg_latency_ms": avg_ms,
                })
                return
            if self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": args.model_id, "object": "model", "owned_by": "local"}]})
                return
            self.send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "Not found"}})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 524288:
                    raise ValueError("Invalid body size")
                data = json.loads(self.rfile.read(size))
                if data.get("stream"):
                    raise ValueError("Streaming not supported")
                messages = data.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("Invalid messages")
                limit = int(data.get("max_completion_tokens") or data.get("max_tokens") or 128)
                limit = max(1, min(limit, 256))

                if not lock.acquire(timeout=120):
                    self.send_json(503, {"error": {"message": "Model busy"}})
                    return
                try:
                    prompt_ids = build_input_ids(messages, tokenizer, lf_template)
                    count = len(prompt_ids)
                    if count + limit > args.max_context:
                        raise ValueError(f"Context {count}+{limit} exceeds {args.max_context}")
                    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
                    attention_mask = torch.ones_like(input_ids)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        gen = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=limit,
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=eos_id,
                            pad_token_id=pad_id,
                        )
                    ms = (time.perf_counter() - t0) * 1000.0
                    ans_ids = gen[0, count:].tolist()
                    answer = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
                    state["completed"] += 1
                    state["total_ms"] += ms
                    if state["completed"] % 25 == 0 or state["completed"] <= 3:
                        print(f"[req #{state['completed']}] prompt={count} out={len(ans_ids)} {ms:.0f}ms -> {answer!r}", flush=True)
                finally:
                    lock.release()

                self.send_json(200, {
                    "id": "chatcmpl-" + uuid.uuid4().hex,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": args.model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop" if ans_ids and ans_ids[-1] == eos_id else "length",
                    }],
                    "usage": {
                        "prompt_tokens": count,
                        "completion_tokens": len(ans_ids),
                        "total_tokens": count + len(ans_ids),
                    },
                })
            except (ValueError, TypeError, KeyError) as e:
                self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception:
                import traceback
                traceback.print_exc()
                self.send_json(500, {"error": {"message": "Inference failed"}})

    print(f"READY http://127.0.0.1:{args.port}/v1 model={args.model_id} adapter={adapter_hash[:12]}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
