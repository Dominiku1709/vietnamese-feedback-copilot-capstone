"""PRD §7: emerging-issue alert. Weekly counts of tickets with (aspect predicted AND ticket negative);
a week is flagged when its count > rolling mean + k*std of the previous `window` weeks and >= min_count.
The same rule on gold labels gives a reference, so model alerts can be scored (precision / recall).

  python -m src.alerts --config configs/alerts.yaml
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import ASPECTS, load_split, targets_matrix
from .evaluate import apply_thresholds
from .runlog import ROOT, load_config, make_run_dir, set_seed

NEG = len(ASPECTS)


def spikes(counts: pd.Series, window: int, k: float, min_count: int) -> pd.DataFrame:
    """counts: weekly series (complete, zero-filled). History = previous `window` weeks, current excluded."""
    hist = counts.shift(1).rolling(window, min_periods=window)
    mean, std = hist.mean(), hist.std(ddof=0)
    flag = (counts > mean + k * std) & (counts >= min_count)
    return pd.DataFrame({"count": counts, "mean": mean.round(2), "std": std.round(2), "alert": flag})


def weekly(dates: pd.Series, mat: np.ndarray) -> pd.DataFrame:
    """mat: (n, 11) binary. Returns weekly counts of aspect AND NEG, one column per aspect, zero-filled."""
    hits = pd.DataFrame(mat[:, :NEG] * mat[:, [NEG]], columns=ASPECTS)
    hits["week"] = dates.dt.to_period("W").dt.start_time.values
    w = hits.groupby("week").sum()
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="7D"), fill_value=0)


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    src = ROOT / cfg["source_run"]
    thresholds = json.loads((src / "metrics.json").read_text(encoding="utf-8"))["test"]["thresholds"]

    frames, preds, golds = [], [], []
    for s in cfg["splits"]:
        df = load_split(s)  # raw split: has date_time, same row order as the probs
        p = np.load(src / f"{s}_probs.npy")
        assert len(df) == len(p), (s, len(df), p.shape)
        frames.append(df); preds.append(apply_thresholds(p, thresholds)); golds.append(targets_matrix(df))
    df = pd.concat(frames, ignore_index=True)
    pred, gold = np.vstack(preds), np.vstack(golds)
    dates = pd.to_datetime(df["date_time"], format="%d/%m/%Y", errors="coerce")  # "2 tuần trước" etc. -> NaT
    ok = dates.notna().to_numpy()

    w_pred, w_gold = weekly(dates[ok].reset_index(drop=True), pred[ok]), weekly(dates[ok].reset_index(drop=True), gold[ok])
    rows, tp, n_pred, n_gold = [], 0, 0, 0
    for a in ASPECTS:
        sp = spikes(w_pred[a], cfg["window"], cfg["k_sigma"], cfg["min_count"])
        sg = spikes(w_gold[a], cfg["window"], cfg["k_sigma"], cfg["min_count"])
        n_pred += int(sp.alert.sum()); n_gold += int(sg.alert.sum()); tp += int((sp.alert & sg.alert).sum())
        for wk in sp.index[sp.alert | sg.alert]:
            rows.append({"week": wk.date().isoformat(), "aspect": a, "pred_count": int(sp.at[wk, "count"]),
                         "pred_mean": sp.at[wk, "mean"], "pred_alert": bool(sp.at[wk, "alert"]),
                         "gold_count": int(sg.at[wk, "count"]), "gold_alert": bool(sg.at[wk, "alert"])})

    run_dir = make_run_dir(cfg)
    alerts = pd.DataFrame(rows).sort_values(["week", "aspect"])
    alerts.to_csv(run_dir / "alerts.csv", index=False)
    span = w_pred.index
    res = {"splits": cfg["splits"], "n_tickets": int(len(df)), "n_dated": int(ok.sum()),
           "n_undated_relative_dates": int((~ok).sum()),
           "weeks": {"first": span.min().date().isoformat(), "last": span.max().date().isoformat(), "n": int(len(span))},
           "median_tickets_per_week": float(pd.Series(1, index=dates[ok]).resample("W").sum().median()),
           "alerts_pred": n_pred, "alerts_gold": n_gold, "alerts_both": tp,
           "precision_vs_gold": round(tp / n_pred, 4) if n_pred else None,
           "recall_vs_gold": round(tp / n_gold, 4) if n_gold else None,
           "rule": {k: cfg[k] for k in ("window", "k_sigma", "min_count")}}
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = w_gold.sum().sort_values(ascending=False).index[:4]  # most-complained-about aspects
    fig, axes = plt.subplots(len(top), 1, figsize=(8, 7), dpi=150, sharex=True)
    for ax, a in zip(axes, top):
        sp = spikes(w_pred[a], cfg["window"], cfg["k_sigma"], cfg["min_count"])
        ax.plot(w_gold.index, w_gold[a], color="grey", lw=1, label="gold labels")
        ax.plot(w_pred.index, w_pred[a], lw=1.2, label="model")
        ax.scatter(sp.index[sp.alert], sp["count"][sp.alert], color="red", zorder=3, s=18, label="model alert")
        ax.set_ylabel(f"{a}\nneg / week", fontsize=8); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title(f"Emerging-issue alert ({' + '.join(cfg['splits'])}; mean + {cfg['k_sigma']}σ of previous {cfg['window']} weeks)")
    fig.tight_layout(); fig.savefig(run_dir / "alerts_timeline.png")
    print(json.dumps(res, ensure_ascii=False))
    print(alerts.to_string(index=False) if len(alerts) else "no alerts")
    print("saved", run_dir)


if __name__ == "__main__":
    main()
