"""Data loading, label parsing, text cleaning and word segmentation for UIT-ViSFD.

Label format in the raw CSVs:  "{BATTERY#Negative};{GENERAL#Positive};{OTHERS};"

Targets (11 binary outputs, multi-label):
  - 10 aspects  -> used for routing to teams
  - NEG         -> 1 if any aspect is Negative, used for priority
{OTHERS} (off-topic content) is not a target: a comment with no aspect goes to the general inbox.

Usage:
  python -m src.data report                       # label distribution -> runs/data_report.json
  python -m src.data segment --segmenter vncorenlp  # cache segmented text in data/processed/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

ASPECTS = ["BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL",
           "PERFORMANCE", "PRICE", "SCREEN", "SER&ACC", "STORAGE"]
LABELS = ASPECTS + ["NEG"]
SPLITS = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}

_TAG_RE = re.compile(r"\{([^}]+)\}")


def parse_label(raw: str) -> dict[str, str]:
    """'{BATTERY#Negative};{OTHERS};' -> {'BATTERY': 'Negative'} (OTHERS dropped)."""
    out = {}
    for tag in _TAG_RE.findall(str(raw)):
        if "#" not in tag:
            continue
        aspect, polarity = tag.split("#", 1)
        out[aspect.strip()] = polarity.strip()
    return out


def to_targets(parsed: dict[str, str]) -> list[int]:
    vec = [int(a in parsed) for a in ASPECTS]
    vec.append(int("Negative" in parsed.values()))
    return vec


def clean_text(text: str) -> str:
    """Minimal, model-agnostic cleaning: Unicode NFC + whitespace. No lowercasing (PhoBERT is cased)."""
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()


def load_split(split: str, segmenter: str = "none") -> pd.DataFrame:
    """Return a frame with columns: text, n_star, label_raw, aspects (dict), y (list[int]),
    plus date_time for the raw split (PRD §7 emerging-issue alert; the segmented caches do not keep it)."""
    if segmenter == "none":
        path = RAW_DIR / SPLITS[split]
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: bash scripts/download_data.sh")
        df = pd.read_csv(path)
        df["text"] = df["comment"].map(clean_text)
    else:
        path = PROC_DIR / f"{split}_{segmenter}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: python -m src.data segment --segmenter {segmenter}")
        df = pd.read_csv(path)
    df = df.rename(columns={"label": "label_raw"})
    df["aspects"] = df["label_raw"].map(parse_label)
    df["y"] = df["aspects"].map(to_targets)
    cols = ["text", "n_star", "label_raw", "aspects", "y"] + (["date_time"] if "date_time" in df else [])
    return df[cols].reset_index(drop=True)


def targets_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.array(df["y"].tolist(), dtype=np.int64)


# ---------------------------------------------------------------- segmentation
def _get_segmenter(name: str):
    if name == "underthesea":
        from underthesea import word_tokenize
        return lambda t: word_tokenize(t, format="text")
    if name == "vncorenlp":
        import py_vncorenlp
        save_dir = str((ROOT / "tools" / "vncorenlp").resolve())  # must be absolute
        os.makedirs(save_dir, exist_ok=True)
        if not os.path.exists(os.path.join(save_dir, "VnCoreNLP-1.2.jar")):
            py_vncorenlp.download_model(save_dir=save_dir)
        cwd = os.getcwd()
        model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir)
        os.chdir(cwd)  # py_vncorenlp changes the working directory on init
        return lambda t: " ".join(model.word_segment(t))
    raise ValueError(f"unknown segmenter {name}")


def segment_all(segmenter: str) -> None:
    seg = _get_segmenter(segmenter)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    for split, fname in SPLITS.items():
        df = pd.read_csv(RAW_DIR / fname)
        df["text"] = [seg(clean_text(t)) for t in df["comment"]]
        out = PROC_DIR / f"{split}_{segmenter}.csv"
        df[["text", "n_star", "label"]].to_csv(out, index=False)
        print(f"{split}: {len(df)} rows -> {out}")
        print("  e.g.", df["text"].iloc[0][:120])


# ---------------------------------------------------------------- data report
def data_report() -> dict:
    report = {}
    for split in SPLITS:
        df = load_split(split)
        y = targets_matrix(df)
        polarity = {a: {"Positive": 0, "Neutral": 0, "Negative": 0} for a in ASPECTS}
        for asp in df["aspects"]:
            for a, p in asp.items():
                polarity[a][p] += 1
        report[split] = {
            "n": len(df),
            "label_counts": dict(zip(LABELS, y.sum(0).tolist())),
            "label_rate": dict(zip(LABELS, np.round(y.mean(0), 4).tolist())),
            "aspect_polarity": polarity,
            "mean_aspects_per_comment": round(float(y[:, :-1].sum(1).mean()), 3),
            "no_aspect_rate": round(float((y[:, :-1].sum(1) == 0).mean()), 4),
            "n_star": df["n_star"].value_counts().sort_index().to_dict(),
            "chars_p50_p95_max": [int(df.text.str.len().quantile(q)) for q in (0.5, 0.95, 1.0)],
        }
    tr, te = load_split("train"), load_split("test")
    report["train_test_text_overlap"] = len(set(tr.text) & set(te.text))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "segment"])
    ap.add_argument("--segmenter", default="vncorenlp", choices=["vncorenlp", "underthesea"])
    args = ap.parse_args()
    if args.cmd == "segment":
        segment_all(args.segmenter)
    else:
        rep = data_report()
        out = ROOT / "runs" / "data_report.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        for split in SPLITS:
            print(split, rep[split]["n"], rep[split]["label_counts"])
        print("saved", out)


if __name__ == "__main__":
    main()
