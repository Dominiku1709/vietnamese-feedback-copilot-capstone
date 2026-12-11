"""PRD §5.4: draft a Vietnamese CS reply grounded in retrieved policy chunks, with citations + guardrail.

  python -m src.reply --config configs/reply.yaml     # drafts replies for a fixed test sample -> review.csv

Only PII-masked text reaches the LLM. Every response is cached in <run>/responses.jsonl keyed by a hash of
(model, options, prompt): re-runs are free and reproducible. Guardrail (FR-4.3): valid JSON, >= 1 citation,
every cited id among the retrieved chunks; otherwise the ticket goes to a human.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

from .pii import mask
from .retrieve import ASPECT_VI

SCHEMA = {
    "type": "object",
    "properties": {
        "reply_vi": {"type": "string"},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
        "needs_human": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["reply_vi", "cited_chunk_ids", "needs_human", "reason"],
}

INSTRUCTIONS_V1 = """Bạn là nhân viên chăm sóc khách hàng của PhoneHub VN (cửa hàng điện thoại hư cấu).
Viết MỘT câu trả lời ngắn (3-6 câu), lịch sự, xưng "PhoneHub VN" và gọi khách là "anh/chị".

Quy tắc bắt buộc:
1. Chỉ dùng thông tin trong các đoạn CHÍNH SÁCH bên dưới. Mọi thời hạn, điều kiện, quyền lợi nêu ra phải có trong đoạn được trích dẫn.
2. Ghi id của mọi đoạn chính sách bạn dùng vào "cited_chunk_ids" (ví dụ "doi-tra#2"). Không bịa id.
3. KHÔNG hứa hoàn tiền, bồi thường, ngày giao hàng, ngày trả máy hay kết quả xử lý nếu chính sách không nói rõ.
4. Nếu bình luận là lời khen, cảm ơn ngắn gọn; chỉ trích dẫn chính sách nếu thật sự liên quan.
5. Nếu không có đoạn chính sách nào phù hợp, hoặc khách đòi hoàn tiền/bồi thường/khiếu nại nghiêm trọng, đặt "needs_human" = true và nêu lý do trong "reason".
6. Các nhãn như [PHONE], [EMAIL], [ID] là thông tin đã được che; không nhắc lại chúng.
Trả lời bằng JSON đúng schema."""

# v2 (2026-11-25, compared with v1 on dev: configs/reply_dev_v*.yaml): fixed salutation, no policy padding on
# praise, pick the policy that matches the complaint, no claims the policy does not make, ids without brackets.
INSTRUCTIONS_V2 = """Bạn là nhân viên chăm sóc khách hàng của PhoneHub VN (cửa hàng điện thoại hư cấu).
Viết MỘT câu trả lời ngắn (3-5 câu) bằng tiếng Việt, lịch sự. Luôn gọi khách đúng nguyên văn là "anh/chị" (không đoán giới tính) và xưng "PhoneHub VN".

Bước 1 - Xác định khách đang: (a) chỉ khen, (b) phàn nàn hoặc báo lỗi, (c) hỏi thông tin.
Bước 2 - Viết trả lời:
(a) Chỉ khen: cảm ơn ngắn gọn và nhắc lại điều khách khen. KHÔNG nêu chính sách nào; "cited_chunk_ids" = [].
(b) Phàn nàn hoặc báo lỗi: xin lỗi, rồi nêu 1-2 bước cụ thể từ đoạn chính sách khớp NHẤT với vấn đề của khách. Nếu máy mới mua bị lỗi, xét chính sách đổi trả (thời hạn tính từ ngày nhận máy) trước chính sách bảo hành.
(c) Hỏi thông tin: trả lời đúng câu hỏi bằng chính sách.

Quy tắc bắt buộc:
1. Chỉ dùng thông tin có trong các đoạn CHÍNH SÁCH. Không tự kết luận điều chính sách không nói (ví dụ: không nói một hiện tượng là "bình thường" nếu chính sách không nói vậy).
2. "cited_chunk_ids" chỉ gồm id của đoạn mà câu trả lời thực sự dùng, viết đúng dạng doi-tra#2 (không có ngoặc vuông). Không bịa id.
3. KHÔNG hứa hoàn tiền, bồi thường, ngày giao hàng, ngày trả máy hay kết quả xử lý.
4. Nếu khách đòi hoàn tiền hoặc bồi thường, đe dọa pháp lý, hoặc không có đoạn chính sách phù hợp với lời phàn nàn: đặt "needs_human" = true và ghi lý do vào "reason".
5. Các nhãn [PHONE], [EMAIL], [ID] là thông tin đã được che; không nhắc lại chúng.
Trả lời bằng JSON đúng schema."""

# v3 = v2 + fixed opening line (v2 wrote "Chị/chị" and "[anh/chị]" on dev) + masked labels are not policy ids
# (v2 cited "[EMAIL]" on dev).
INSTRUCTIONS_V3 = INSTRUCTIONS_V2.replace(
    'Luôn gọi khách đúng nguyên văn là "anh/chị" (không đoán giới tính) và xưng "PhoneHub VN".',
    'Câu đầu tiên luôn là: Dạ, PhoneHub VN chào anh/chị.\n'
    'Trong cả câu trả lời, gọi khách là anh/chị (không đoán giới tính, không dùng ngoặc) và xưng PhoneHub VN.',
).replace(
    "5. Các nhãn [PHONE], [EMAIL], [ID] là thông tin đã được che; không nhắc lại chúng.",
    "5. Các nhãn [PHONE], [EMAIL], [ID] trong bình luận là thông tin đã được che: không nhắc lại và KHÔNG phải id chính sách.",
)
assert INSTRUCTIONS_V3.count("Dạ, PhoneHub VN chào anh/chị.") == 1 and "KHÔNG phải id" in INSTRUCTIONS_V3

# v4 = v3 without rule 5: on dev, v3 copied "[PHONE]" from that rule into replies as a phone-model name.
# The masked-label note is added only when the comment really contains a mask (see build_prompt).
INSTRUCTIONS_V4 = INSTRUCTIONS_V3.replace(
    "\n5. Các nhãn [PHONE], [EMAIL], [ID] trong bình luận là thông tin đã được che: không nhắc lại và KHÔNG phải id chính sách.", "")
assert "[PHONE]" not in INSTRUCTIONS_V4
MASK_NOTE = "Lưu ý: các nhãn dạng [PHONE], [EMAIL], [ID] trong bình luận là thông tin đã được che; không nhắc lại, không phải id chính sách.\n"
MASK_RE = re.compile(r"\[(PHONE|EMAIL|ID)\]")

PROMPTS = {"v1": INSTRUCTIONS_V1, "v2": INSTRUCTIONS_V2, "v3": INSTRUCTIONS_V3, "v4": INSTRUCTIONS_V4}


def build_prompt(comment_masked: str, triage: dict, chunks: list[dict], version: str = "v1") -> str:
    policy = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in chunks)
    aspects = ", ".join(ASPECT_VI[a] for a in triage["aspects"]) or "không xác định"
    note = MASK_NOTE if version == "v4" and MASK_RE.search(comment_masked) else ""
    return (f"{PROMPTS[version]}\n\n{note}CHÍNH SÁCH:\n{policy}\n\n"
            f"PHÂN LOẠI TỰ ĐỘNG: chủ đề = {aspects}; mức ưu tiên = {triage['priority']}\n\n"
            f"BÌNH LUẬN CỦA KHÁCH:\n{comment_masked}")


def call_ollama(url: str, model: str, prompt: str, options: dict, cache: dict, cache_file: Path | None) -> dict:
    key = hashlib.sha256(json.dumps([model, options, prompt], ensure_ascii=False).encode()).hexdigest()
    if key in cache:
        return {**cache[key], "cached": True}
    body = {"model": model, "prompt": prompt, "format": SCHEMA, "stream": False, "think": False, "options": options}
    req = urllib.request.Request(f"{url}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=300))
    rec = {"key": key, "response": r["response"], "latency_s": round(time.time() - t0, 2),
           "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")}
    cache[key] = rec
    if cache_file:
        with open(cache_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {**rec, "cached": False}


def check_guardrail(raw: str, retrieved_ids: list[str], require_citation: bool = True) -> tuple[dict | None, list[str]]:
    """Returns (parsed reply or None, list of failures). Empty list = guardrail passed."""
    try:
        out = json.loads(raw)
        assert isinstance(out.get("reply_vi"), str) and isinstance(out.get("cited_chunk_ids"), list)
    except Exception:
        return None, ["invalid_json"]
    fails = []
    if require_citation and not out["cited_chunk_ids"]:
        fails.append("no_citation")
    if set(out["cited_chunk_ids"]) - set(retrieved_ids):
        fails.append("citation_not_retrieved")
    if not out["reply_vi"].strip():
        fails.append("empty_reply")
    return out, fails


def draft(comment: str, triage: dict, retriever, cfg: dict, cache: dict, cache_file: Path | None = None) -> dict:
    """Used by the API too. triage: {"aspects": [...], "priority": ...}."""
    masked = mask(comment)
    chunks = retriever.search(masked, triage["aspects"], k=cfg["top_k"])
    ids = [c["chunk_id"] for c in chunks]
    llm = call_ollama(cfg["ollama_url"], cfg["model"],
                      build_prompt(masked, triage, chunks, cfg.get("prompt_version", "v1")), cfg["options"],
                      cache, cache_file)
    # FR-4.3 says every reply needs a citation; "negative_only" lets a plain thank-you on praise go uncited
    require = cfg.get("require_citation", "always") == "always" or triage["priority"] == "High"
    out, fails = check_guardrail(llm["response"], ids, require)
    return {"comment_masked": masked, "retrieved_ids": ids, "chunks": {c["chunk_id"]: c for c in chunks},
            "reply": out, "guardrail_failures": fails, "guardrail_ok": not fails,
            "llm_needs_human": bool(out and out.get("needs_human")),
            "latency_s": llm["latency_s"], "prompt_tokens": llm["prompt_tokens"],
            "output_tokens": llm["output_tokens"], "cached": llm["cached"]}


def main():
    import sys
    import numpy as np
    import pandas as pd
    from .data import ASPECTS, load_split
    from .evaluate import apply_thresholds
    from .hitl import compile_keywords, hitl_reasons, load_gate
    from .retrieve import Retriever
    from .routing import route_from_vector
    from .runlog import ROOT, load_config, make_run_dir, set_seed
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    hcfg = load_config(ROOT / cfg["hitl_config"])
    thresholds, tau = load_gate(hcfg, ROOT)
    kws = compile_keywords(hcfg["risk_keywords"])
    retriever = Retriever(load_config(ROOT / cfg["retrieval_config"]))

    sp = cfg["sample"]["split"]
    raw = load_split(sp)  # LLM sees the unsegmented (then masked) text
    probs = np.load(ROOT / hcfg["source_run"] / f"{sp}_probs.npy")
    pred = apply_thresholds(probs, thresholds)
    rng = np.random.default_rng(cfg["seed"])
    neg_idx = np.flatnonzero(pred[:, len(ASPECTS)] == 1)
    oth_idx = np.flatnonzero(pred[:, len(ASPECTS)] == 0)
    sample = sorted(rng.choice(neg_idx, cfg["sample"]["n_negative"], replace=False).tolist()
                    + rng.choice(oth_idx, cfg["sample"]["n_other"], replace=False).tolist())

    run_dir = make_run_dir(cfg)
    cache_file = run_dir / "responses.jsonl"
    cache = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line); cache[rec["key"]] = rec

    rows = []
    for n, i in enumerate(sample, 1):
        route = route_from_vector(pred[i])
        d = draft(raw["text"][i], route, retriever, cfg, cache, cache_file)
        reasons = hitl_reasons(probs[i], thresholds, tau, raw["text"][i], kws, guardrail_ok=d["guardrail_ok"])
        r = d["reply"] or {}
        rows.append({
            "test_idx": i, "comment_masked": d["comment_masked"], "aspects": ",".join(route["aspects"]),
            "teams": "|".join(route["teams"]), "priority": route["priority"],
            "retrieved_ids": ",".join(d["retrieved_ids"]), "cited_ids": ",".join(r.get("cited_chunk_ids", [])),
            "cited_text": "\n\n".join(f"[{c}] {d['chunks'][c]['text']}" for c in r.get("cited_chunk_ids", [])
                                      if c in d["chunks"]),
            "reply_vi": r.get("reply_vi", ""), "llm_needs_human": d["llm_needs_human"], "llm_reason": r.get("reason", ""),
            "guardrail_failures": ",".join(d["guardrail_failures"]), "hitl_reasons": ",".join(reasons),
            "needs_human": bool(reasons) or d["llm_needs_human"],
            "latency_s": d["latency_s"], "prompt_tokens": d["prompt_tokens"], "output_tokens": d["output_tokens"],
            # filled by the owner (FR-4.4): y/n, count, y/n, free text
            "faithful": "", "unsupported_claims": "", "tone_ok": "", "notes": "",
        })
        print(f"[{n}/{len(sample)}] idx={i} {d['latency_s']}s{' (cached)' if d['cached'] else ''} "
              f"cited={r.get('cited_chunk_ids')} fails={d['guardrail_failures']}")

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "review.csv", index=False, encoding="utf-8-sig")  # utf-8-sig: opens correctly in Excel
    lat = df.latency_s.to_numpy()
    fails = df.guardrail_failures.str.split(",").explode().loc[lambda s: s != ""].value_counts().to_dict()
    res = {"model": cfg["model"], "n": len(df), "sample_test_idx": sample,
           "guardrail_pass_rate": round(float((df.guardrail_failures == "").mean()), 4),
           "guardrail_failures": fails,
           "llm_needs_human_rate": round(float(df.llm_needs_human.mean()), 4),
           "needs_human_rate": round(float(df.needs_human.mean()), 4),
           "mean_citations": round(float(df.cited_ids.map(lambda s: len(s.split(",")) if s else 0).mean()), 2),
           "mean_citations_by_priority": df.assign(n=df.cited_ids.map(lambda s: len(s.split(",")) if s else 0))
                                           .groupby("priority").n.mean().round(2).to_dict(),
           # salutation: must say "anh/chị", never the "chị/chị" / gender-guessing slips seen with v1
           "salutation_ok_rate": round(float(df.reply_vi.map(
               lambda s: "anh/chị" in s.lower() and not re.search(r"chị/chị|anh/anh", s.lower())).mean()), 4),
           # reply mentions a [PHONE]/[EMAIL]/[ID] label that is not in the masked comment (= invented)
           "placeholder_leak_rate": round(float(df.apply(
               lambda r: bool(set(MASK_RE.findall(r.reply_vi)) - set(MASK_RE.findall(r.comment_masked))), axis=1).mean()), 4),
           "latency_s": {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2)},
           "max_prompt_tokens": int(df.prompt_tokens.max()), "num_ctx": cfg["options"]["num_ctx"],
           "note": "latency = first (uncached) call on the owner's RTX 4050 6 GB laptop"}
    assert res["max_prompt_tokens"] < cfg["options"]["num_ctx"], "prompt truncated: raise num_ctx"
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "sample_test_idx"}, ensure_ascii=False))
    print("saved", run_dir)


if __name__ == "__main__":
    main()
