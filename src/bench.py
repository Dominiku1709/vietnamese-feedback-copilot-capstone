"""PRD FR-7.2: CPU latency of the served triage path (segment + tokenise + PhoBERT), PyTorch FP32.

  python -m src.bench --config configs/bench_latency.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time

import numpy as np


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    import torch
    from .api import Pipeline
    from .data import clean_text, load_split
    from .runlog import ROOT, load_config, make_run_dir, set_seed
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    p = Pipeline(load_config(ROOT / cfg["serve_config"]))
    texts = [clean_text(t) for t in load_split("test")["text"]]  # real comment lengths
    default_threads = torch.get_num_threads()

    def run_batch(batch):
        enc = p.tok([p.segment(t) for t in batch], truncation=True, max_length=p.max_length,
                    padding=True, return_tensors="pt")
        with torch.no_grad():
            torch.sigmoid(p.model(**enc).logits)

    res = {"cpu": cpu_name(), "logical_cpus": __import__("os").cpu_count(), "torch": torch.__version__,
           "torch_default_threads": default_threads, "model_dir": load_config(ROOT / cfg["serve_config"])["model_dir"],
           "precision": "fp32", "results": []}
    i = 0
    for th in cfg["threads"]:
        torch.set_num_threads(th or default_threads)
        for bs in cfg["batch_sizes"]:
            n_batches = math.ceil(cfg["timed"] / bs)
            for _ in range(math.ceil(cfg["warmup"] / bs)):
                run_batch(texts[i:i + bs]); i = (i + bs) % (len(texts) - bs)
            lat = []
            for _ in range(n_batches):
                t0 = time.perf_counter(); run_batch(texts[i:i + bs]); lat.append((time.perf_counter() - t0) * 1000)
                i = (i + bs) % (len(texts) - bs)
            lat = np.array(lat)
            r = {"threads": torch.get_num_threads(), "batch_size": bs, "n_batches": n_batches,
                 "batch_ms_p50": round(float(np.percentile(lat, 50)), 1),
                 "batch_ms_p95": round(float(np.percentile(lat, 95)), 1),
                 "per_item_ms_p50": round(float(np.percentile(lat, 50)) / bs, 1),
                 "throughput_per_s": round(1000 * bs * n_batches / lat.sum(), 1)}
            res["results"].append(r)
            print(r, flush=True)
    torch.set_num_threads(default_threads)
    run_dir = make_run_dir(cfg)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("cpu:", res["cpu"], "| saved", run_dir)


if __name__ == "__main__":
    main()
