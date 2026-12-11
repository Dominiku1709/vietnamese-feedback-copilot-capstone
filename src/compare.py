"""Collect every runs/*/metrics.json into one comparison table (mean ± std across seeds).

  python -m src.compare            -> prints and writes runs/summary.md
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import yaml

from .runlog import ROOT

KEYS = ["aspect_micro_f1", "aspect_macro_f1", "neg_f1",
        "routing_team_exact_match", "priority_accuracy", "auto_route_rate"]


def main(split: str = "test"):
    groups = defaultdict(list)
    for mfile in sorted((ROOT / "runs").glob("*/metrics.json")):
        cfg = yaml.safe_load((mfile.parent / "config.yaml").read_text())
        m = json.loads(mfile.read_text())
        groups[cfg["run_name"]].append({**{k: m[split][k] for k in KEYS},
                                        "train_seconds": m.get("train_seconds", np.nan)})
    lines = [f"Split: **{split}**  (mean ± std over seeds; n = number of seeds)\n",
             "| run | n | " + " | ".join(KEYS) + " | train s |",
             "|" + "---|" * (len(KEYS) + 3)]
    for name, runs in groups.items():
        cells = []
        for k in KEYS + ["train_seconds"]:
            v = np.array([r[k] for r in runs], dtype=float)
            cells.append(f"{v.mean():.4f} ± {v.std():.4f}" if len(v) > 1 else f"{v[0]:.4f}"
                         if k != "train_seconds" else f"{v.mean():.0f}")
        lines.append(f"| {name} | {len(runs)} | " + " | ".join(cells) + " |")
    out = "\n".join(lines)
    print(out)
    (ROOT / "runs" / "summary.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
