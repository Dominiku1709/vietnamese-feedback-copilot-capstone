"""Baseline: TF-IDF (word 1-2 grams) + one-vs-rest logistic regression.

  python -m src.baseline --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from .data import LABELS, load_split, targets_matrix
from .evaluate import evaluate_and_save, print_headline
from .runlog import load_config, make_run_dir, set_seed


def build(cfg: dict) -> Pipeline:
    m = cfg["model"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=tuple(m["ngram_range"]),
                                  min_df=m["min_df"], sublinear_tf=True)),
        ("clf", OneVsRestClassifier(LogisticRegression(C=m["C"], class_weight=m.get("class_weight"),
                                                       max_iter=2000, random_state=cfg["seed"]))),
    ])


def top_features(pipe: Pipeline, k: int = 15) -> dict:
    """Explainability for the baseline: highest-weight n-grams per label."""
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    out = {}
    for lab, est in zip(LABELS, pipe.named_steps["clf"].estimators_):
        w = est.coef_.ravel()
        out[lab] = {"positive": vocab[np.argsort(-w)[:k]].tolist(),
                    "negative": vocab[np.argsort(w)[:k]].tolist()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)

    seg = cfg["data"]["segmenter"]
    train, dev, test = (load_split(s, seg) for s in ("train", "dev", "test"))

    pipe = build(cfg)
    t0 = time.time()
    pipe.fit(train["text"], targets_matrix(train))
    train_sec = time.time() - t0

    thresholds = [cfg["threshold"]] * len(LABELS)
    results = {"train_seconds": round(train_sec, 1)}
    for name, df in (("dev", dev), ("test", test)):
        probs = pipe.predict_proba(df["text"])
        results[name] = evaluate_and_save(run_dir, name, df, probs, thresholds)
        print_headline(f"{cfg['run_name']} {name}", results[name])

    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (run_dir / "top_features.json").write_text(json.dumps(top_features(pipe), indent=2, ensure_ascii=False))
    joblib.dump(pipe, run_dir / "model.joblib")
    print("saved", run_dir)


if __name__ == "__main__":
    main()
