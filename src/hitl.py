"""PRD §5.5 human-in-the-loop rules. A ticket goes to a human if ANY rule fires; the API returns the codes.

  python -m src.hitl --config configs/hitl.yaml     # trigger rates + auto-handled accuracy on dev/test

Codes: low_confidence, service_complaint (NEG + SER&ACC), risk_keyword:<kw>, reply_guardrail_failed, no_aspect.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter

import numpy as np

from .coverage import routing_confidence, route_ok
from .data import ASPECTS, LABELS, load_split, targets_matrix
from .evaluate import apply_thresholds

SER, NEG = ASPECTS.index("SER&ACC"), len(ASPECTS)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().replace("_", " ")


def compile_keywords(keywords: list[str]) -> list[tuple[str, re.Pattern]]:
    return [(kw, re.compile(r"(?<!\w)" + re.escape(_norm(kw)) + r"(?!\w)")) for kw in keywords]


def hitl_reasons(probs: np.ndarray, thresholds, tau: float, text: str, keywords,
                 guardrail_ok: bool | None = None) -> list[str]:
    """probs: 11 sigmoid outputs (data.LABELS order) for ONE ticket. keywords: compile_keywords(...) output.
    guardrail_ok: None = no reply drafted yet (triage only)."""
    probs = np.asarray(probs, dtype=float)
    pred = apply_thresholds(probs[None], thresholds)[0]
    reasons = []
    if routing_confidence(probs[None], thresholds)[0] < tau:
        reasons.append("low_confidence")
    if pred[NEG] and pred[SER]:
        reasons.append("service_complaint")
    t = _norm(text)
    reasons += [f"risk_keyword:{kw}" for kw, rx in keywords if rx.search(t)]
    if guardrail_ok is False:
        reasons.append("reply_guardrail_failed")
    if not pred[:NEG].any():
        reasons.append("no_aspect")
    return reasons


def load_gate(cfg: dict, root) -> tuple[list[float], float]:
    thresholds = json.loads((root / cfg["source_run"] / "metrics.json").read_text(encoding="utf-8"))["test"]["thresholds"]
    tau = json.loads((root / cfg["tau_from"]).read_text(encoding="utf-8"))["test"]["tau"]
    return thresholds, float(tau)


def main():
    from .runlog import ROOT, load_config, make_run_dir, set_seed
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    thresholds, tau = load_gate(cfg, ROOT)
    kws = compile_keywords(cfg["risk_keywords"])

    res = {"tau": tau, "thresholds": dict(zip(LABELS, thresholds))}
    for s in ("dev", "test"):
        seg = load_split(s, cfg["data"]["segmenter"])
        raw = load_split(s)  # keywords are matched on the unsegmented text
        probs = np.load(ROOT / cfg["source_run"] / f"{s}_probs.npy")
        assert len(probs) == len(seg) == len(raw)
        reasons = [hitl_reasons(p, thresholds, tau, t, kws) for p, t in zip(probs, raw["text"])]
        y, pred = targets_matrix(seg), apply_thresholds(probs, thresholds)
        ok = route_ok(y, pred)
        auto = np.array([not r for r in reasons])
        neg = y[:, NEG] == 1
        counts = Counter(r.split(":")[0] for rs in reasons for r in rs)
        res[s] = {
            "n": int(len(auto)),
            "auto_handled": round(float(auto.mean()), 4),
            "human_queue": round(float(1 - auto.mean()), 4),
            "accuracy_auto": round(float(ok[auto].mean()), 4) if auto.any() else None,
            "neg_missed_in_auto": int((auto & neg & (pred[:, NEG] == 0)).sum()),
            "trigger_rate": {k: round(v / len(auto), 4) for k, v in counts.most_common()},
            "keywords_hit": dict(Counter(r.split(":", 1)[1] for rs in reasons for r in rs
                                         if r.startswith("risk_keyword")).most_common()),
        }
    run_dir = make_run_dir(cfg)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in ("dev", "test"):
        print(s, json.dumps(res[s], ensure_ascii=True))
    print("saved", run_dir)


if __name__ == "__main__":
    main()
