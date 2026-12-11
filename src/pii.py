"""PII masking before any LLM call or log write (PRD §6.3). Regex only: phones, emails, long ID/order numbers.

  python -m src.pii --config configs/pii.yaml     # precision/recall on data/eval/pii_cases.jsonl

Known gap: personal names and addresses are NOT masked (no NER); the eval set includes them on purpose.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

# Order matters: earlier patterns win on overlap (an email can contain digits, a phone is a long digit run).
PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    # VN mobile (0 + 9 digits) or landline (0 + 10 digits), also +84/84/0084; single space/dot/dash between digits
    # a bare "0" must be followed directly by a digit, so decimals like "0.8412345678" are not phones
    ("PHONE", re.compile(r"(?<![\w+.])(?:(?:\+84|0084|84)[ .\-]?|0)\d(?:[ .\-]?\d){8,9}(?!\w)")),
    # 6+ digit run, optional short letter prefix (DH20231105, IMEI, CCCD, account no.);
    # not a price ("8000000 đ", "2410000₫") or a benchmark score ("270000 điểm").
    # shortcut: runs ending in "000" are treated as VND prices, so an ID ending in 000 is missed; add NER if it matters
    ("ID", re.compile(r"(?<![\w.,])(?:[A-Za-z]{1,4}[-_]?)?\d{6,}(?<!000)(?![\w.,₫])"
                      r"(?!\s*(?:₫|(?:đ|vnđ|vnd|đồng|k|tr|triệu|điểm)\b))", re.IGNORECASE)),
]


def find(text: str) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for kind, rx in PATTERNS:
        for m in rx.finditer(text):
            if not any(m.start() < e and s < m.end() for _, s, e in spans):
                spans.append((kind, m.start(), m.end()))
    return sorted(spans, key=lambda x: x[1])


def mask(text: str) -> str:
    for kind, s, e in reversed(find(text)):
        text = text[:s] + f"[{kind}]" + text[e:]
    return text


def evaluate(cases: list[dict]) -> dict:
    """Span-overlap match, type-agnostic (for privacy any mask is a hit); recall also broken down by gold type."""
    tp = fp = fn = 0
    by_type = Counter(); hit_type = Counter(); failures = []
    for c in cases:
        pred = find(c["text"])
        gold = []
        for kind, sub in c["entities"]:
            s = c["text"].index(sub)
            gold.append((kind, s, s + len(sub)))
        overlap = lambda a, b: a[1] < b[2] and b[1] < a[2]
        for g in gold:
            by_type[g[0]] += 1
            if any(overlap(g, p) for p in pred):
                tp += 1; hit_type[g[0]] += 1
            else:
                fn += 1; failures.append({"missed": c["text"][g[1]:g[2]], "type": g[0], "text": c["text"]})
        for p in pred:
            if not any(overlap(g, p) for g in gold):
                fp += 1; failures.append({"false_mask": c["text"][p[1]:p[2]], "type": p[0], "text": c["text"]})
    return {
        "n_cases": len(cases), "n_entities": tp + fn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "recall_by_type": {k: f"{hit_type[k]}/{n}" for k, n in sorted(by_type.items())},
        "failures": failures,
    }


def main():
    import sys
    from .runlog import ROOT, load_config, make_run_dir
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    lines = (ROOT / cfg["cases"]).read_text(encoding="utf-8").splitlines()
    res = evaluate([json.loads(l) for l in lines if l.strip()])
    if cfg.get("scan_splits"):  # counts only: never write matched text (it may be real PII)
        from .data import load_split
        res["dataset_scan_counts"] = {s: dict(Counter(k for t in load_split(s)["text"] for k, _, _ in find(t)))
                                      for s in cfg["scan_splits"]}
    run_dir = make_run_dir(cfg)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "failures"}, ensure_ascii=False))
    for f in res["failures"]:
        print("  ", json.dumps(f, ensure_ascii=False))
    print("saved", run_dir)


if __name__ == "__main__":
    main()
