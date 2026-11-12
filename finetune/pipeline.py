from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
import os

import yaml

from .core import (HOME, ROOT, Renderer, SPLITS, TASKS, json_text, load_seeds, read_jsonl,
                   semantic_errors, sha, source_fingerprint, strict_commands, write_jsonl)

#把前面生成的训练用的种子完善一下，包装为大模型的响应格式：messages [.....],并且生成对应的哈希指纹，用于后续的验证和对比
def build(seed_dir: Path, output: Path, force=False) -> dict:
    rows = load_seeds(seed_dir)
    if output.exists() and any(output.iterdir()) and not force:
        raise ValueError("Output exists; use --force to rebuild generated artifacts")
    output.mkdir(parents=True, exist_ok=True)
    renderer, info, counts, lengths = Renderer(), {}, {}, []
    fingerprint = source_fingerprint()
    for task in TASKS:
        for split in SPLITS:
            selected = [row for row in rows if row["task"] == task and row["split"] == split]
            if not selected:
                raise ValueError(f"No examples: {task}/{split}")
            rendered, training = [], []
            for row in selected:
                prompt = renderer.render(row)
                messages = prompt + [{"role": "assistant", "content": row["output"]}]
                rendered.append({**row, "messages": messages, "prompt_sha256": sha(json_text(prompt))})
                training.append({"messages": messages})
                lengths.append(sum(len(message["content"]) for message in messages))
            name = f"{task}_{split}"
            write_jsonl(output / f"{name}.jsonl", training)
            write_jsonl(output / f"{name}.manifest.jsonl", rendered)
            info[name] = {
                "file_name": f"{name}.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
                "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                         "assistant_tag": "assistant", "system_tag": "system"},
            }
            counts[name] = len(selected)
    (output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = {path.name: sha(path.read_bytes()) for path in sorted(output.glob("*.jsonl"))}
    artifacts["dataset_info.json"] = sha((output / "dataset_info.json").read_bytes())
    manifest = {
        "schema_version": 1, "kind": "synthetic_bootstrap", "human_reviewed": sum(row["human_reviewed"] for row in rows),
        "source_fingerprint": fingerprint, "seed_fingerprint": sha(json_text(rows)), "examples": len(rows),
        "groups": len({row["group_id"] for row in rows}), "counts": counts,
        "artifacts": artifacts,
        "labels": dict(Counter(f"{row['task']}:{row['label']}" for row in rows)),
        "characters": {"max": max(lengths), "median": statistics.median(lengths)},
        "token_lengths": "not_measured; run preflight with a local tokenizer before training",
        "training_run": False, "model_evaluation_run": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

#确保「你要拿去训练/评测的数据集」和「当前版本的代码与种子」严格对齐、可信、可复现。对每一个json文件的哈希指纹进行验证，确保与manifest.json中的哈希指纹一致，
# 同时验证项目代码（prompt、Flow、schema 等）的指纹。
def validate(seed_dir: Path, output: Path) -> dict:
    rows = load_seeds(seed_dir)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_fingerprint"] != source_fingerprint() or manifest["seed_fingerprint"] != sha(json_text(rows)):
        raise ValueError("Prompt/Flow/schema or seed drift: rebuild the dataset")
    for name, checksum in manifest["artifacts"].items():
        if sha((output / name).read_bytes()) != checksum:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    renderer, total = Renderer(), 0
    for task in TASKS:
        for split in SPLITS:
            expected = [row for row in rows if row["task"] == task and row["split"] == split]
            records = read_jsonl(output / f"{task}_{split}.manifest.jsonl")
            training = read_jsonl(output / f"{task}_{split}.jsonl")
            if len(records) != len(expected) or len(training) != len(expected):
                raise ValueError(f"Truncated dataset: {task}/{split}")
            for seed, row, train in zip(expected, records, training):
                messages = renderer.render(seed) + [{"role": "assistant", "content": seed["output"]}]
                if row["id"] != seed["id"] or row["messages"] != messages or train != {"messages": messages}:
                    raise ValueError(f"Artifact mismatch: {seed['id']}")
                if row["prompt_sha256"] != sha(json_text(messages[:-1])):
                    raise ValueError(f"Prompt checksum mismatch: {seed['id']}")
            total += len(records)
    return {"passed": True, "examples": total, "groups": manifest["groups"], "counts": manifest["counts"]}


def preflight(dataset: Path, tokenizer_path: Path, cutoff: int, config: Path | None = None) -> dict:
    """User-operated tokenizer-only check. Never download a model or load its weights."""
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_fingerprint"] != source_fingerprint():
        raise ValueError("Dataset does not match current project prompts")
    from .tokencheck import check
    return check(dataset, tokenizer_path, cutoff, config)

#判断数据集是否符合要求，包括哈希指纹、文件名、ID重复等，并且加载数据集中的所有样本
def evaluation_rows(dataset: Path) -> list[dict]:
    manifest = json.loads((dataset.parent / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_fingerprint"] != source_fingerprint():
        raise ValueError("Dataset does not match current project prompts")
    if manifest["artifacts"].get(dataset.name) != sha(dataset.read_bytes()):
        raise ValueError("Evaluation dataset checksum mismatch; use the build output")
    if not dataset.name.endswith(".manifest.jsonl"):
        raise ValueError("Evaluation requires metadata from a .manifest.jsonl file")
    rows = read_jsonl(dataset)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate dataset IDs")
    return rows

#对于rows中的每个样本，调用大模型进行预测，将预测结果写入output文件
def predict(dataset: Path, output: Path, base_url: str, model: str, key_env: str,
            max_calls: int, timeout: int = 90):
    """Explicit user command only. One HTTP call per example; no hidden retries."""
    if output.exists():
        raise ValueError("Prediction output already exists")
    rows = evaluation_rows(dataset)
    if len(rows) > max_calls:
        raise ValueError(f"Budget exceeded: need {len(rows)} calls, limit is {max_calls}")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Invalid API base URL")
    api_key = os.environ.get(key_env, "")
    if not api_key and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(f"Remote endpoint requires environment variable {key_env}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for row in rows:
            payload = {"model": model, "messages": row["messages"][:-1], "temperature": 0,
                       "max_tokens": 256 if row["task"] == "command" else 1024, "stream": False}
            request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key or 'EMPTY'}"})
            item = {"id": row["id"], "prompt_sha256": row["prompt_sha256"], "model": model,
                    "output": "", "error": None}
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    body = json.load(response)
                choice = body["choices"][0]
                item["output"] = choice["message"].get("content") or ""
                item["usage"] = body.get("usage", {})
                if choice.get("finish_reason") != "stop":
                    item["error"] = f"finish_reason:{choice.get('finish_reason')}"
            except Exception as error:
                # Do not echo headers, tokens, endpoint credentials, or arbitrary remote error bodies.
                item["error"] = type(error).__name__
            item["latency_ms"] = round((time.monotonic() - started) * 1000, 2)
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
            file.flush()
    return {"predictions": len(rows), "model": model, "path": str(output)}

#对于rows中的每个样本，根据预测结果和真实标签，判断是否符合要求，将结果写入output文件
#
def score(dataset: Path, predictions: Path, output: Path) -> dict:
    rows, predicted = evaluation_rows(dataset), read_jsonl(predictions)
    ids = [row["id"] for row in rows]
    predicted_ids = [row["id"] for row in predicted]
    if len(set(predicted_ids)) != len(predicted_ids) or set(ids) != set(predicted_ids):
        raise ValueError("Missing, duplicate, or extra prediction IDs")
    lookup, renderer, details = {row["id"]: row for row in predicted}, Renderer(), []
    for row in rows:
        item, errors = lookup[row["id"]], []
        text = item.get("output", "")
        if item.get("prompt_sha256") != row["prompt_sha256"]:
            raise ValueError(f"Prediction does not match the prompt: {row['id']}")
        if item.get("error"):
            errors.append("inference_error")
        errors += semantic_errors(row, text, renderer)
        exact = False
        if not errors:
            if row["task"] == "command":
                kwargs = {"flow_ids": renderer.flow_ids, "domain": renderer.domain, "context": row.get("context", {})}
                exact = strict_commands(text, **kwargs) == strict_commands(row["output"], **kwargs)
            elif row["task"] in {"nlg", "rag_answer", "chitchat"}:
                exact = True  # Fact contract only; fluency and full semantics require human review.
            elif row["task"] == "retrieval_route":
                exact = json.loads(text) == json.loads(row["output"])
            elif row["task"] == "cypher_validate":
                exact = bool(json.loads(text)) == bool(json.loads(row["output"]))
            else:
                exact = " ".join(text.split()).rstrip(";") == " ".join(row["output"].split()).rstrip(";")
        details.append({"id": row["id"], "task": row["task"], "label": row["label"],
                        "priority": row.get("priority", "P1"), "passed": exact and not errors, "errors": errors})
    per_task = {}
    gates = yaml.safe_load((HOME / "configs/evaluation.yml").read_text(encoding="utf-8"))
    for task in sorted({row["task"] for row in rows}):
        selected = [item for item in details if item["task"] == task]
        rate = sum(item["passed"] for item in selected) / len(selected)
        p0_failed = sum(not item["passed"] and item["priority"] == "P0" for item in selected)
        hard_failures = sum(bool(item["errors"]) for item in selected)
        per_task[task] = {"tested": len(selected), "passed": sum(item["passed"] for item in selected),
                          "contract_pass_rate": rate, "p0_failed": p0_failed, "hard_failures": hard_failures,
                          "gate_passed": rate >= gates["minimum_contract_pass_rate"][task] and p0_failed == 0 and hard_failures == 0}
    scorer = {str(path.relative_to(HOME)): sha(path.read_bytes()) for path in
              [HOME / "core.py", HOME / "pipeline.py", HOME / "configs/evaluation.yml"]}
    report = {"schema_version": 1, "evalset_sha256": sha(json_text(rows)), "scorer_sha256": sha(json_text(scorer)),
              "source_fingerprint": source_fingerprint(), "models": sorted({item.get("model", "unspecified") for item in predicted}),
              "tasks": per_task, "gate_passed": all(item["gate_passed"] for item in per_task.values()),
              "limits": "Pointwise contracts, not task success. Answer tasks only use fact guards and need human review; Cypher needs Neo4j EXPLAIN/result checks.",
              "details": details}
    if output.exists():
        raise ValueError("Score output exists; use a new run name")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

#对比两个评估报告，判断是否符合要求
def compare(baseline: Path, candidate: Path) -> dict:
    before, after = [json.loads(path.read_text(encoding="utf-8")) for path in (baseline, candidate)]
    if (before["evalset_sha256"] != after["evalset_sha256"] or before["source_fingerprint"] != after["source_fingerprint"]
            or before["scorer_sha256"] != after["scorer_sha256"]):
        raise ValueError("Cannot compare different evaluation inputs or prompt versions")
    if set(before["tasks"]) != set(after["tasks"]):
        raise ValueError("Task scopes differ")
    old = {item["id"]: item for item in before["details"]}
    if len(old) != len(before["details"]) or len({item["id"] for item in after["details"]}) != len(after["details"]) or set(old) != {item["id"] for item in after["details"]}:
        raise ValueError("Comparison case scopes differ or contain duplicate IDs")
    regressions = [item["id"] for item in after["details"] if old[item["id"]]["passed"] and not item["passed"]]
    return {"passed": after["gate_passed"] and not regressions, "regressions": regressions,
            "candidate_gate_passed": after["gate_passed"]}
