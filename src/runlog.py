"""Reproducibility helpers: seeding and one folder per run with config + environment."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "git_commit": _git_commit()}
    for mod in ("numpy", "sklearn", "torch", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["gpu"] = "n/a"
    return info


def make_run_dir(cfg: dict) -> Path:
    run_dir = ROOT / "runs" / f"{cfg['run_name']}_seed{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    meta = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **env_info()}
    (run_dir / "env.json").write_text(json.dumps(meta, indent=2))
    return run_dir
