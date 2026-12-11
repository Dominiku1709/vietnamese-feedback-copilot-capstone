"""PRD §4.5 improvement: per-label decision thresholds tuned on dev, reported on test.

  python -m src.tune --config configs/thresholds_phobert_seg.yaml

Reads <source_run>/{dev,test}_probs.npy (no retraining) and writes a new run folder with the same
files as any other run, plus the 0.5-threshold "before" numbers for the before/after table.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .data import LABELS, load_split, targets_matrix
from .evaluate import compute_metrics, evaluate_and_save, print_headline, tune_thresholds
from .runlog import ROOT, load_config, make_run_dir, set_seed

KEYS = ["aspect_micro_f1", "aspect_macro_f1", "neg_f1", "routing_team_exact_match",
        "priority_accuracy", "auto_route_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])

    src = ROOT / cfg["source_run"]
    seg = cfg["data"]["segmenter"]
    splits = {s: (load_split(s, seg), np.load(src / f"{s}_probs.npy")) for s in ("dev", "test")}
    before = json.loads((src / "metrics.json").read_text(encoding="utf-8"))

    # Self-check: 0.5 thresholds on the stored probs must reproduce the source run's metrics,
    # otherwise the probs rows and the data rows are not aligned (wrong segmenter / data version).
    for s, (df, p) in splits.items():
        assert len(df) == len(p), f"{s}: {len(df)} rows vs probs {p.shape}"
        again = compute_metrics(targets_matrix(df), (p >= 0.5).astype(int))
        for k in KEYS:
            assert abs(again[k] - before[s][k]) < 1e-4, f"{s} {k}: {again[k]} != stored {before[s][k]}"

    lo, hi, step = cfg["grid"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 2)
    df_dev, p_dev = splits["dev"]
    thresholds = tune_thresholds(targets_matrix(df_dev), p_dev, grid)  # dev only; test stays frozen

    run_dir = make_run_dir(cfg)
    results = {"source_run": cfg["source_run"], "thresholds": dict(zip(LABELS, thresholds))}
    for s, (df, p) in splits.items():
        results[s] = evaluate_and_save(run_dir, s, df, p, thresholds)
        print_headline(f"{cfg['run_name']} {s}", results[s])
    results["before"] = {s: {k: before[s][k] for k in KEYS} | {"neg_recall": before[s]["per_label"]["NEG"]["recall"]}
                         for s in ("dev", "test")}
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    after = results["test"]
    print("\nTEST  metric                    0.5      tuned    delta")
    for k in KEYS + ["neg_recall"]:
        b = results["before"]["test"][k]
        a = after["per_label"]["NEG"]["recall"] if k == "neg_recall" else after[k]
        print(f"      {k:<24}  {b:.4f}   {a:.4f}   {a - b:+.4f}")
    print("thresholds:", results["thresholds"])
    print("saved", run_dir)


if __name__ == "__main__":
    main()
