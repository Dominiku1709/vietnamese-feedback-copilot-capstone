"""PRD §2.2: coverage vs. accuracy of confidence-gated auto-routing.

  python -m src.coverage --config configs/coverage_phobert_seg.yaml

A ticket is auto-handled when its confidence >= tau, otherwise it goes to a human.
confidence: label   -> PRD §2.2 definition, min over the 11 labels of max(p, 1 - p)
confidence: routing -> only what changes the routing: per-team and NEG certainty, measured from the
                       dev-tuned thresholds (a BATTERY/PERFORMANCE mix-up keeps the same team)
tau = the lowest confidence (largest coverage) whose auto-handled share on DEV reaches target_accuracy;
the same tau is then applied to TEST. Writes coverage.json (not metrics.json, so src.compare skips it),
curve_<split>.csv and coverage_curve.png.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import ASPECTS, LABELS, load_split, targets_matrix
from .evaluate import apply_thresholds
from .routing import TEAM_OF_ASPECT, route_from_vector
from .runlog import ROOT, load_config, make_run_dir, set_seed

NEG = len(ASPECTS)


def ticket_confidence(probs: np.ndarray) -> np.ndarray:
    return np.maximum(probs, 1 - probs).min(axis=1)


def routing_confidence(probs: np.ndarray, thresholds) -> np.ndarray:
    """Per label: 0 at its threshold, 1 at p=0 or p=1. Team predicted -> its most certain positive aspect;
    team absent -> its least certain aspect (all must be safely below threshold). Ticket = min over teams + NEG."""
    t = np.asarray(thresholds)
    pos = probs >= t
    cert = np.where(pos, (probs - t) / (1 - t), (t - probs) / t)
    parts = [cert[:, NEG]]
    for team in sorted(set(TEAM_OF_ASPECT.values())):
        idx = [ASPECTS.index(a) for a, tm in TEAM_OF_ASPECT.items() if tm == team]
        c, on = cert[:, idx], pos[:, idx]
        parts.append(np.where(on.any(1), np.where(on, c, -np.inf).max(1), c.min(1)))
    return np.min(parts, axis=0)


def route_ok(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per ticket: team set AND priority both correct (= auto-route correct)."""
    out = []
    for g, q in zip(y, pred):
        rg, rq = route_from_vector(g), route_from_vector(q)
        out.append(rg["teams"] == rq["teams"] and rg["priority"] == rq["priority"])
    return np.array(out)


def curve(conf: np.ndarray, ok: np.ndarray) -> pd.DataFrame:
    """One row per candidate tau (each distinct confidence): coverage and accuracy of conf >= tau."""
    order = np.argsort(-conf)
    c, k = conf[order], ok[order]
    n_cov = np.arange(1, len(c) + 1)
    acc = np.cumsum(k) / n_cov
    last = np.r_[c[1:] != c[:-1], True]  # keep the last index of each tie group: conf >= tau includes all ties
    return pd.DataFrame({"tau": c[last], "n_auto": n_cov[last], "coverage": n_cov[last] / len(c),
                         "accuracy": acc[last]})


def at_tau(tau: float, conf, ok, y, pred) -> dict:
    auto = conf >= tau
    neg = y[:, NEG] == 1
    return {
        "tau": round(float(tau), 4),
        "coverage": round(float(auto.mean()), 4),
        "n_auto": int(auto.sum()), "n_total": int(len(conf)),
        "accuracy_auto": round(float(ok[auto].mean()), 4) if auto.any() else None,
        "accuracy_human_share": round(float(ok[~auto].mean()), 4) if (~auto).any() else None,
        "neg_recall_model": round(float(pred[neg, NEG].mean()), 4),
        # angry customers that were auto-handled AND predicted Normal: nobody looks at them
        "neg_missed_in_auto": int((auto & neg & (pred[:, NEG] == 0)).sum()),
        "neg_recall_with_human_review": round(float(1 - (auto & neg & (pred[:, NEG] == 0)).sum() / neg.sum()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    src = ROOT / cfg["source_run"]
    thresholds = json.loads((src / "metrics.json").read_text(encoding="utf-8"))["test"]["thresholds"]

    data = {}
    for s in ("dev", "test"):
        df, probs = load_split(s, cfg["data"]["segmenter"]), np.load(src / f"{s}_probs.npy")
        assert len(df) == len(probs), (s, len(df), probs.shape)
        y, pred = targets_matrix(df), apply_thresholds(probs, thresholds)
        conf = (routing_confidence(probs, thresholds) if cfg.get("confidence", "label") == "routing"
                else ticket_confidence(probs))
        data[s] = (conf, route_ok(y, pred), y, pred)

    target = cfg["target_accuracy"]
    dev_curve = curve(*data["dev"][:2])
    ok_rows = dev_curve[dev_curve.accuracy >= target]
    if ok_rows.empty:
        raise SystemExit(f"no tau reaches {target} accuracy on dev")
    tau = float(ok_rows.tau.min())  # largest coverage that still meets the target

    run_dir = make_run_dir(cfg)
    res = {"source_run": cfg["source_run"], "thresholds": dict(zip(LABELS, thresholds)),
           "target_accuracy": target, "target_neg_recall": cfg["target_neg_recall"],
           "confidence": cfg.get("confidence", "label"), "tau_chosen_on": "dev"}
    for s in ("dev", "test"):
        res[s] = at_tau(tau, *data[s])
        res[s]["no_gate"] = at_tau(0.0, *data[s])  # everything auto-handled = plain auto-route rate
        curve(*data[s][:2]).to_csv(run_dir / f"curve_{s}.csv", index=False)
    (run_dir / "coverage.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # self-check: with no gate, accuracy equals the source run's auto-route rate
    src_auto = json.loads((src / "metrics.json").read_text(encoding="utf-8"))["test"]["auto_route_rate"]
    assert abs(res["test"]["no_gate"]["accuracy_auto"] - src_auto) < 1e-4, (res["test"]["no_gate"], src_auto)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for s, style in (("dev", "--"), ("test", "-")):
        c = curve(*data[s][:2])
        ax.plot(c.coverage * 100, c.accuracy * 100, style, label=f"{s} ({res['confidence']} confidence)")
    if cfg.get("compare_with"):  # overlay the test curve of an earlier coverage run (the "before")
        b = pd.read_csv(ROOT / cfg["compare_with"] / "curve_test.csv")
        ax.plot(b.coverage * 100, b.accuracy * 100, ":", color="grey", label="test (label confidence, PRD)")
    t = res["test"]
    ax.axhline(target * 100, color="grey", lw=0.8)
    ax.plot(t["coverage"] * 100, t["accuracy_auto"] * 100, "o", color="black")
    ax.annotate(f"tau={tau:.3f} (dev)\ntest: {t['coverage']:.0%} auto at {t['accuracy_auto']:.1%}",
                (t["coverage"] * 100, t["accuracy_auto"] * 100), xytext=(10, -35), textcoords="offset points")
    ax.set(xlabel="tickets auto-handled (%)", ylabel="routing accuracy on auto-handled (%)",
           title=f"Confidence-gated auto-routing — {res['confidence']} confidence", ylim=(60, 100.5))
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(run_dir / "coverage_curve.png")

    for s in ("dev", "test"):
        r = res[s]
        print(f"[{s}] tau={r['tau']}  auto={r['coverage']:.1%} ({r['n_auto']}/{r['n_total']})  "
              f"acc_auto={r['accuracy_auto']:.4f}  acc_human_share={r['accuracy_human_share']}  "
              f"neg_recall={r['neg_recall_model']}  neg_missed_in_auto={r['neg_missed_in_auto']}  "
              f"neg_recall_with_review={r['neg_recall_with_human_review']}  | no gate acc={r['no_gate']['accuracy_auto']}")
    print("saved", run_dir)


if __name__ == "__main__":
    main()
