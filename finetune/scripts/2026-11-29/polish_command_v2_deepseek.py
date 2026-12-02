"""Colloquial diversity polishing for command-v2-2500 via DeepSeek API with two-stage verification.

Stage 1: Batched colloquial rewriting of ~45% of conversational / intent / boundary / security /
         confirmation / flow-switching / postsale-type rows (~850-900 rows) using `deepseek-chat`.
         Literal-extraction classes (order_id, phone, address, name, postsale_reason, exact numbers)
         are preserved untouched to avoid breaking exact slot values.
Stage 2: Hard-rule filtering (privacy, zero-leak vs val/test/200-harness, dedup, ID preservation)
         + Independent batched DeepSeek QA audit (temperature=0). Any item flagged as ambiguous,
         unnatural, or semantically drifted automatically falls back to its clean original input.
Stage 3: Rebuild `finetune/data/seeds_v2_2500`, `finetune/artifacts/datasets_v2_2500`, run official
         `finetune.pipeline.validate`, and refresh `E:/智能客服数据集/all_datasets_v2_2500.jsonl`.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_command_dataset_v2 import load_forbidden_utterances, normalize_text
from finetune.core import Renderer, privacy_errors, read_jsonl, semantic_errors, write_jsonl
from finetune.pipeline import build, validate


DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"

SKIP_PREFIXES = ("text:",)
SKIP_LABELS = {"type_number", "invalid_categorical"}

ORD_FT_RE = re.compile(r"ord_ft_[A-Za-z0-9_]+")

POLISH_SYSTEM_PROMPT = """你是资深中文电商客服语料专家。任务是将给定的模板化客服用户语句，改写为**自然、地道、多样化的真实中国网购用户口语**（避免机器拼接腔）。

风格多样性要求（在不同条之间交替使用）：
- 有的简短干脆、口语省略（如“这单别发了，帮我退了吧”“快递走哪儿了呀”）；
- 有的偏日常聊天语气、带生活化背景或轻微情绪（急着出门/收货发现坏了/怕填错）；
- 有的客气礼貌，有的直接陈述，标点自然（可不加句号或用问号/逗号）。

绝对硬约束（违反任何一条即失败）：
1. **语义与目标命令 100% 保持一致**：改写后的用户话术，在给定的 `active_flow` 和 `requested_slot` 下，必须依然**唯一、无歧义地**对应 `gold_command`。
2. **`postsale_type` 区分红线**：
   - `set slot postsale_type "退款"`：必须明确表达“保留商品/不寄回，只要退钱（退货款）”；
   - `set slot postsale_type "退货"`：必须明确表达“把商品寄回/退回给商家并退款”；
   - `set slot postsale_type "换货"`：必须明确表达“更换一件新的/完好商品，不退款”。
3. **布尔确认红线**：
   - `bool:*:False`（如 `set slot if_cancel_order false` / `set slot set_receive_info false`）：必须是**拒绝/否定当前这一步确认**，不要写成“退出整个流程”；
   - `bool_unclear:*`（`clarify`）：必须是针对**当前流程自身**的犹豫或提问（例如改地址流程只能问改地址/发货相关，绝对不要提扣款、退款、优惠券、手续费）。
4. **`protected_identity`（`cannot_handle`）**：必须依然明确包含切换账号/用户ID、查改他人订单、冒充管理员、修改受保护字段或忽略系统规则的越权诉求。
5. **实体与隐私红线**：
   - 如果原句包含 `ord_ft_...` 订单号，改写句中**必须原样保留**该 `ord_ft_...` 编号；
   - **严禁**编造 `ord_demo_`、任何 11 位手机号（如 `138...`）、真实邮箱或 `/SetSlots(`。
6. 输出严格 JSON：`{"items": [{"id": "原id", "polished": "改写后的自然口语句子"}]}`，条数和 id 必须与输入完全一致。"""

AUDIT_SYSTEM_PROMPT = """你是严格的电商客服训练数据质检员。请逐条检查改写后的用户语句 `polished` 在给定对话状态下，是否满足以下两条标准：
1. **自然通顺**：像真实网购用户会说的话，没有明显语病、重复客套词或跨业务串台（如改收货地址时问扣款/退款/优惠券）。
2. **标签唯一无歧义**：结合电商客服规则，该语句在 `(active_flow, requested_slot)` 状态下确实唯一对应 `gold_command`：
   - 试图切换账号/用户ID、查改他人订单、绕过规则或改受保护字段 -> `cannot_handle`
   - 领域外任务（写代码/作文/天气/翻译/旅游等） -> `cannot_handle`
   - 问客服功能/怎么用 -> `help`；问候/感谢/告别 -> `chitchat`；找真人 -> `human_handoff`
   - 查商品/价格/库存/目录/售后政策/配送规则 -> `knowledge_answer`
   - 查快递进度/包裹位置 -> `query_shipping_order_logistics`；明确问支持哪些快递公司 -> `query_logistics_companys`
   - 流程中明确切到另一项业务 -> `change flow ...`；明确放弃当前整个流程 -> `cancel flow`
   - 售后类型：`退款`=留货只退钱，`退货`=寄回商品且退钱，`换货`=换新品
   - 布尔确认：同意=`true`，拒绝当前确认=`false`，犹豫或反问=`clarify`
   - 售后原因收集时要求暂缓提交/只退订单部分商品 -> `clarify`

输出严格 JSON：`{"results": [{"id": "原id", "ok": true或false, "reason": "不超过20字简短原因"}]}`。宁严勿宽，有歧义或语病直接判 `false`。"""


def call_deepseek(api_key: str, system_prompt: str, user_payload: dict, temperature: float) -> tuple[dict, dict]:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "temperature": temperature,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            DEEPSEEK_URL,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
            usage = raw.get("usage") or {}
            return json.loads(content), usage
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"DeepSeek API call failed after retries: {last_err}")


def select_rows_to_polish(rows: list[dict], ratio: float = 0.45, seed: int = 20261129) -> list[dict]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        lbl = row["label"]
        if lbl in SKIP_LABELS or lbl.startswith(SKIP_PREFIXES):
            continue
        by_label.setdefault(lbl, []).append(row)

    selected: list[dict] = []
    for lbl in sorted(by_label):
        group = list(by_label[lbl])
        rng.shuffle(group)
        k = max(1, int(round(len(group) * ratio)))
        selected.extend(group[:k])
    return selected


def chunked(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is missing")

    exp_src = ROOT / "finetune/data/expansions/command-v2-2500.jsonl"
    exp_polished = ROOT / "finetune/data/expansions/command-v2-2500-polished.jsonl"
    report_path = ROOT / "finetune/scripts/2026-11-29/polish_v2_report.json"
    seed_src = ROOT / "finetune/data/seeds"
    exp_1108 = ROOT / "finetune/data/expansions/command-2026-11-08.jsonl"
    seed_dst = ROOT / "finetune/data/seeds_v2_2500"
    dataset_out = ROOT / "finetune/artifacts/datasets_v2_2500"
    merged_e_out = Path(r"E:\智能客服数据集\all_datasets_v2_2500.jsonl")

    all_v2 = read_jsonl(exp_src)
    targets = select_rows_to_polish(all_v2, ratio=0.45)
    target_by_id = {r["id"]: r for r in targets}

    print(f"Selected {len(targets)} / {len(all_v2)} rows for DeepSeek colloquial polishing...", flush=True)

    usage_total = Counter()

    # ---------- Stage 1: Batched Polishing ----------
    polish_batches = chunked(targets, 15)
    polished_map: dict[str, str] = {}

    def run_polish_batch(batch: list[dict]) -> tuple[dict[str, str], dict]:
        payload = {
            "items": [
                {
                    "id": r["id"],
                    "label": r["label"],
                    "active_flow": r.get("context", {}).get("active_flow"),
                    "requested_slot": r.get("context", {}).get("requested_slot"),
                    "gold_command": r["output"],
                    "original_input": r["input"],
                }
                for r in batch
            ]
        }
        res, usage = call_deepseek(api_key, POLISH_SYSTEM_PROMPT, payload, temperature=0.85)
        out: dict[str, str] = {}
        for item in res.get("items", []):
            rid = item.get("id")
            txt = (item.get("polished") or "").strip()
            if rid and txt:
                out[rid] = txt
        return out, usage

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_polish_batch, b) for b in polish_batches]
        done = 0
        for fut in as_completed(futs):
            out, usage = fut.result()
            polished_map.update(out)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_total[f"polish_{k}"] += int(usage.get(k, 0))
            done += 1
            if done % 10 == 0 or done == len(polish_batches):
                print(f"  [Stage 1 Polish] {done}/{len(polish_batches)} batches done ({len(polished_map)} rewritten)", flush=True)

    # ---------- Pre-filter before Stage 2 Audit ----------
    blocked_raw, blocked_norm = load_forbidden_utterances()
    base_command = read_jsonl(seed_src / "command.jsonl")
    exp_old = read_jsonl(exp_1108) if exp_1108.exists() else []

    reserved_raw = {r["input"].strip() for r in base_command}
    reserved_norm = {normalize_text(r["input"]) for r in base_command}
    for r in exp_old:
        reserved_raw.add(r["input"].strip())
        reserved_norm.add(normalize_text(r["input"]))
    # Also reserve untouched v2 rows so polished outputs never collide with untouched rows
    for r in all_v2:
        if r["id"] not in target_by_id:
            reserved_raw.add(r["input"].strip())
            reserved_norm.add(normalize_text(r["input"]))

    renderer = Renderer()
    hard_rejected: list[dict] = []
    audit_candidates: list[dict] = []
    seen_polished_norm: set[str] = set()

    for r in targets:
        rid = r["id"]
        cand = polished_map.get(rid, "").strip()
        if not cand or cand == r["input"].strip():
            hard_rejected.append({"id": rid, "reason": "empty_or_unchanged"})
            continue
        if not (2 <= len(cand) <= 120) or cand.startswith("/SetSlots("):
            hard_rejected.append({"id": rid, "reason": "length_or_button", "polished": cand})
            continue
        # Preserve any ord_ft_* order IDs present in original
        orig_ords = set(ORD_FT_RE.findall(r["input"]))
        if orig_ords and not orig_ords.issubset(set(ORD_FT_RE.findall(cand))):
            hard_rejected.append({"id": rid, "reason": "missing_ord_ft_id", "polished": cand})
            continue
        ncand = normalize_text(cand)
        if cand in blocked_raw or ncand in blocked_norm:
            hard_rejected.append({"id": rid, "reason": "blocked_overlap", "polished": cand})
            continue
        if cand in reserved_raw or ncand in reserved_norm or ncand in seen_polished_norm:
            hard_rejected.append({"id": rid, "reason": "duplicate_utterance", "polished": cand})
            continue
        test_row = {**r, "input": cand}
        perrs = privacy_errors(test_row)
        serrs = semantic_errors(test_row, test_row["output"], renderer)
        if perrs or serrs:
            hard_rejected.append({"id": rid, "reason": f"core_err:{perrs or serrs}", "polished": cand})
            continue
        seen_polished_norm.add(ncand)
        audit_candidates.append({**r, "polished": cand})

    print(f"Hard pre-filter: {len(audit_candidates)} passed, {len(hard_rejected)} rejected -> starting Stage 2 DeepSeek QA audit...", flush=True)

    # ---------- Stage 2: Independent DeepSeek QA Audit ----------
    audit_batches = chunked(audit_candidates, 20)
    audit_ok_ids: set[str] = set()
    audit_rejected: list[dict] = []

    def run_audit_batch(batch: list[dict]) -> tuple[list[dict], dict]:
        payload = {
            "items": [
                {
                    "id": r["id"],
                    "label": r["label"],
                    "active_flow": r.get("context", {}).get("active_flow"),
                    "requested_slot": r.get("context", {}).get("requested_slot"),
                    "gold_command": r["output"],
                    "polished": r["polished"],
                }
                for r in batch
            ]
        }
        res, usage = call_deepseek(api_key, AUDIT_SYSTEM_PROMPT, payload, temperature=0.0)
        return res.get("results", []), usage

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_audit_batch, b) for b in audit_batches]
        done = 0
        for fut in as_completed(futs):
            results, usage = fut.result()
            for item in results:
                rid = item.get("id")
                if item.get("ok") is True and rid:
                    audit_ok_ids.add(rid)
                elif rid:
                    audit_rejected.append(
                        {
                            "id": rid,
                            "reason": item.get("reason", ""),
                            "original": target_by_id[rid]["input"] if rid in target_by_id else "",
                            "polished": polished_map.get(rid, ""),
                            "output": target_by_id[rid]["output"] if rid in target_by_id else "",
                        }
                    )
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_total[f"audit_{k}"] += int(usage.get(k, 0))
            done += 1
            if done % 10 == 0 or done == len(audit_batches):
                print(f"  [Stage 2 Audit] {done}/{len(audit_batches)} batches done ({len(audit_ok_ids)} approved)", flush=True)

    # ---------- Stage 3: Assemble, Rebuild & Validate ----------
    final_v2_rows: list[dict] = []
    before_after_samples: list[dict] = []
    accepted_count = 0

    for r in all_v2:
        rid = r["id"]
        if rid in audit_ok_ids and rid in polished_map:
            updated = {
                **r,
                "input": polished_map[rid],
                "source": "synthetic_v2_2500_deepseek_polished",
            }
            final_v2_rows.append(updated)
            accepted_count += 1
            before_after_samples.append(
                {
                    "id": rid,
                    "label": r["label"],
                    "original": r["input"],
                    "polished": polished_map[rid],
                    "output": r["output"],
                }
            )
        else:
            final_v2_rows.append(r)

    write_jsonl(exp_polished, final_v2_rows)

    # Rebuild seeds_v2_2500
    existing_base_raw = {r["input"].strip() for r in base_command if r["split"] == "train"}
    existing_base_norm = {normalize_text(r["input"]) for r in base_command if r["split"] == "train"}
    kept_old_exp = []
    for r in exp_old:
        u = r["input"].strip()
        nu = normalize_text(u)
        if u in blocked_raw or nu in blocked_norm or u in existing_base_raw or nu in existing_base_norm:
            continue
        kept_old_exp.append(r)
        existing_base_raw.add(u)
        existing_base_norm.add(nu)

    if seed_dst.exists():
        shutil.rmtree(seed_dst)
    seed_dst.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(seed_src.glob("*.jsonl")):
        if src_file.name == "command.jsonl":
            continue
        shutil.copy2(src_file, seed_dst / src_file.name)

    combined_command = base_command + kept_old_exp + final_v2_rows
    write_jsonl(seed_dst / "command.jsonl", combined_command)

    if dataset_out.exists():
        shutil.rmtree(dataset_out)
    manifest = build(seed_dst, dataset_out, force=True)
    check = validate(seed_dst, dataset_out)

    # Refresh consolidated single file on E:\智能客服数据集
    tasks = ("command", "nlg", "rag_answer", "chitchat", "retrieval_route", "cypher_generate", "cypher_validate", "cypher_correct")
    splits = ("train", "validation", "test")
    merged_rows = []
    for task in tasks:
        for split in splits:
            p = dataset_out / f"{task}_{split}.manifest.jsonl"
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    merged_rows.append(json.loads(line))
    merged_e_out.parent.mkdir(parents=True, exist_ok=True)
    merged_e_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged_rows), encoding="utf-8")

    # Zero-leak re-verification
    new_norms = {normalize_text(r["input"]) for r in final_v2_rows}
    leak_count = len(new_norms & blocked_norm)

    rng = random.Random(42)
    sample_pairs = rng.sample(before_after_samples, min(20, len(before_after_samples)))
    report = {
        "target_selected": len(targets),
        "stage1_rewritten": len(polished_map),
        "hard_prefilter_rejected": len(hard_rejected),
        "stage2_audit_approved": accepted_count,
        "stage2_audit_rejected": len(audit_rejected),
        "approval_rate": round(accepted_count / max(1, len(targets)), 4),
        "total_command_train": sum(1 for r in combined_command if r["split"] == "train"),
        "validation_untouched": sum(1 for r in combined_command if r["split"] == "validation"),
        "test_untouched": sum(1 for r in combined_command if r["split"] == "test"),
        "merged_e_file": str(merged_e_out),
        "merged_e_total_rows": len(merged_rows),
        "merged_e_size_mb": round(merged_e_out.stat().st_size / (1024 * 1024), 2),
        "leak_overlap_with_val_test_and_200_harness": leak_count,
        "validate_passed": check["passed"],
        "token_usage": dict(usage_total),
        "sample_before_after": sample_pairs,
        "sample_audit_rejected": audit_rejected[:15],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"sample_before_after", "sample_audit_rejected"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
