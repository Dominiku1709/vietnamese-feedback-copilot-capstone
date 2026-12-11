"""Metrics at three levels + error dump for analysis.

  1. Component:  per-label P/R/F1, aspect micro/macro-F1, NEG F1
  2. Business:   routing exact match (team set), priority accuracy,
                 auto-route rate (teams AND priority both correct = ticket needs no human fix)
  3. Errors:     errors.csv (one row per wrongly routed ticket, with an empty `pattern`
                 column to fill by hand) + error_summary.json (error rate by slice)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .data import ASPECTS, LABELS
from .routing import route_from_vector

N_ASP = len(ASPECTS)


def apply_thresholds(probs: np.ndarray, thresholds) -> np.ndarray:
    return (probs >= np.asarray(thresholds)).astype(int)


def tune_thresholds(y_dev: np.ndarray, p_dev: np.ndarray, grid=None) -> list[float]:
    """Per-label threshold maximizing F1 on DEV (never on test)."""
    grid = np.round(np.arange(0.1, 0.91, 0.05), 2) if grid is None else grid
    best = []
    for j in range(y_dev.shape[1]):
        scores = [f1_score(y_dev[:, j], p_dev[:, j] >= t, zero_division=0) for t in grid]
        best.append(float(grid[int(np.argmax(scores))]))
    return best


def compute_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, zero_division=0)
    per_label = {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                       "f1": round(float(f[i]), 4), "support": int(s[i])}
                 for i, lab in enumerate(LABELS)}
    ya, pa = y[:, :N_ASP], pred[:, :N_ASP]

    gold_routes = [route_from_vector(v) for v in y]
    pred_routes = [route_from_vector(v) for v in pred]
    team_ok = np.array([g["teams"] == q["teams"] for g, q in zip(gold_routes, pred_routes)])
    prio_ok = np.array([g["priority"] == q["priority"] for g, q in zip(gold_routes, pred_routes)])

    return {
        "aspect_micro_f1": round(float(f1_score(ya, pa, average="micro", zero_division=0)), 4),
        "aspect_macro_f1": round(float(f1_score(ya, pa, average="macro", zero_division=0)), 4),
        "aspect_exact_match": round(float((ya == pa).all(1).mean()), 4),
        "neg_f1": per_label["NEG"]["f1"],
        "routing_team_exact_match": round(float(team_ok.mean()), 4),
        "priority_accuracy": round(float(prio_ok.mean()), 4),
        "auto_route_rate": round(float((team_ok & prio_ok).mean()), 4),
        "per_label": per_label,
    }


def _len_bucket(n: int) -> str:
    return "<100" if n < 100 else "100-200" if n < 200 else "200-400" if n < 400 else ">=400"


def error_table(df: pd.DataFrame, y: np.ndarray, pred: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    rows = []
    for i in range(len(df)):
        g, q = route_from_vector(y[i]), route_from_vector(pred[i])
        gold_set, pred_set = set(g["aspects"]), set(q["aspects"])
        rows.append({
            "idx": i,
            "text": df["text"].iloc[i],
            "n_star": int(df["n_star"].iloc[i]),
            "gold_labels": df["label_raw"].iloc[i],
            "missed_aspects": ",".join(sorted(gold_set - pred_set)),
            "extra_aspects": ",".join(sorted(pred_set - gold_set)),
            "gold_teams": "|".join(g["teams"]), "pred_teams": "|".join(q["teams"]),
            "gold_priority": g["priority"], "pred_priority": q["priority"],
            "neg_prob": round(float(probs[i, N_ASP]), 3),
            "team_ok": g["teams"] == q["teams"], "priority_ok": g["priority"] == q["priority"],
            "n_chars": len(df["text"].iloc[i]),
            "n_gold_aspects": len(gold_set),
            "pattern": "",  # fill by hand: teencode, sarcasm, implicit aspect, label noise, ...
        })
    return pd.DataFrame(rows)


def error_summary(tab: pd.DataFrame) -> dict:
    tab = tab.assign(error=~(tab.team_ok & tab.priority_ok), len_bucket=tab.n_chars.map(_len_bucket))
    err = tab[tab.error]
    slice_rate = lambda col: {str(k): {"n": int(len(v)), "error_rate": round(float(v.error.mean()), 4)}
                              for k, v in tab.groupby(col)}
    count = lambda col: Counter(a for s in err[col] for a in s.split(",") if a).most_common()
    return {
        "n_errors": int(len(err)), "n_total": int(len(tab)),
        "by_length": slice_rate("len_bucket"),
        "by_star": slice_rate("n_star"),
        "by_n_gold_aspects": slice_rate("n_gold_aspects"),
        "most_missed_aspects": count("missed_aspects"),
        "most_extra_aspects": count("extra_aspects"),
        "priority_errors": {
            "missed_negative(FN)": int(((tab.gold_priority == "High") & (tab.pred_priority == "Normal")).sum()),
            "false_alarm(FP)": int(((tab.gold_priority == "Normal") & (tab.pred_priority == "High")).sum()),
        },
    }


def evaluate_and_save(run_dir: Path, split_name: str, df: pd.DataFrame, probs: np.ndarray,
                      thresholds) -> dict:
    y = np.array(df["y"].tolist())
    pred = apply_thresholds(probs, thresholds)
    metrics = compute_metrics(y, pred)
    metrics["thresholds"] = [float(t) for t in np.broadcast_to(thresholds, (len(LABELS),))]

    run_dir = Path(run_dir)
    np.save(run_dir / f"{split_name}_probs.npy", probs)
    pd.DataFrame(metrics["per_label"]).T.to_csv(run_dir / f"{split_name}_per_label.csv")
    tab = error_table(df, y, pred, probs)
    tab[~(tab.team_ok & tab.priority_ok)].to_csv(run_dir / f"{split_name}_errors.csv", index=False)
    (run_dir / f"{split_name}_error_summary.json").write_text(
        json.dumps(error_summary(tab), indent=2, ensure_ascii=False))
    return metrics


def print_headline(name: str, m: dict) -> None:
    keys = ["aspect_micro_f1", "aspect_macro_f1", "neg_f1", "routing_team_exact_match",
            "priority_accuracy", "auto_route_rate"]
    print(f"[{name}] " + "  ".join(f"{k}={m[k]:.4f}" for k in keys))
