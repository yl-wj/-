"""Parameterized loopback-only OpenAI-compatible server for local Qwen3-4B adapters (WSL Unsloth)."""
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

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", required=True)
parser.add_argument("--model-id", required=True)
parser.add_argument("--port", type=int, default=8766)
args = parser.parse_args()

ADAPTER = Path(args.adapter)
MODEL_ID = args.model_id
PORT = args.port

from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(ADAPTER),
    max_seq_length=4096,
    load_in_4bit=True,
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    device_map={"": 0},
    local_files_only=True,
)
if not getattr(model, "peft_config", None):
    raise RuntimeError("Adapter is not loaded")
FastLanguageModel.for_inference(model)
model.generation_config.max_length = None

lock = threading.Lock()
state = {"completed": 0, "total_ms": 0.0}
adapter_hash = hashlib.sha256((ADAPTER / "adapter_model.safetensors").read_bytes()).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def send_json(self, status, data):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            avg = round(state["total_ms"] / state["completed"], 1) if state["completed"] else 0.0
            self.send_json(200, {"status": "ok", "model": MODEL_ID, "adapter_sha256": adapter_hash, "completed_requests": state["completed"], "avg_latency_ms": avg})
            return
        if self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]})
            return
        self.send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "Not found"}})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(size))
            if data.get("stream"):
                raise ValueError("Streaming not supported")
            messages = data.get("messages")
            limit = int(data.get("max_completion_tokens") or data.get("max_tokens") or 128)
            limit = max(1, min(limit, 256))
            if not lock.acquire(timeout=120):
                self.send_json(503, {"error": {"message": "Model busy"}})
                return
            try:
                inputs = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_tensors="pt", return_dict=True,
                )
                count = inputs["input_ids"].shape[-1]
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                t0 = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    )
                ms = (time.perf_counter() - t0) * 1000.0
                ids = generated[0, count:].tolist()
                answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
                state["completed"] += 1
                state["total_ms"] += ms
            finally:
                lock.release()
            self.send_json(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop" if ids and ids[-1] == tokenizer.eos_token_id else "length",
                }],
                "usage": {"prompt_tokens": count, "completion_tokens": len(ids), "total_tokens": count + len(ids)},
            })
        except (ValueError, TypeError, KeyError) as e:
            self.send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception:
            import traceback
            traceback.print_exc()
            self.send_json(500, {"error": {"message": "Inference failed"}})


print(f"READY http://127.0.0.1:{PORT}/v1 model={MODEL_ID} adapter={adapter_hash[:12]}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
