"""LIME explanations for misrouted tickets (works for the PhoBERT model dir or baseline model.joblib).

  python -m src.explain --run runs/phobert_seg_seed42 --model /kaggle/working/artifacts/phobert_seg_seed42 -n 8

For each of the first N errors in <run>/test_errors.csv it explains the label that went wrong
(first missed aspect, else first extra aspect, else NEG) and writes:
  <run>/lime/<idx>_<label>.html   (open in a browser, screenshot for the report)
  <run>/lime/summary.json         (top words per example)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer

from .data import LABELS


def load_predict_fn(model_path: str, max_length: int = 256):
    if model_path.endswith(".joblib"):
        import joblib
        pipe = joblib.load(model_path)
        return lambda texts: pipe.predict_proba(list(texts))

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()

    @torch.no_grad()
    def predict(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i + bs]), truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
        return np.vstack(out)
    return predict


def label_to_explain(row) -> str:
    for col in ("missed_aspects", "extra_aspects"):
        if isinstance(row[col], str) and row[col]:
            return row[col].split(",")[0]
    return "NEG"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder containing test_errors.csv")
    ap.add_argument("--model", required=True, help="HF model dir or model.joblib")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=500)
    args = ap.parse_args()

    run = Path(args.run)
    errors = pd.read_csv(run / "test_errors.csv").head(args.n)
    predict = load_predict_fn(args.model)
    explainer = LimeTextExplainer(class_names=["no", "yes"], random_state=42)
    out_dir = run / "lime"
    out_dir.mkdir(exist_ok=True)

    summary = []
    for _, row in errors.iterrows():
        label = label_to_explain(row)
        j = LABELS.index(label)
        def fn(texts, j=j):
            p = predict(texts)[:, j]
            return np.stack([1 - p, p], axis=1)
        exp = explainer.explain_instance(row["text"], fn, num_features=10, num_samples=args.num_samples)
        exp.save_to_file(str(out_dir / f"{row['idx']}_{label.replace('&', 'and')}.html"))
        summary.append({"idx": int(row["idx"]), "label": label,
                        "error": "missed" if label in str(row["missed_aspects"]).split(",") else
                                 "extra" if label in str(row["extra_aspects"]).split(",") else "priority",
                        "p_label": round(float(predict([row["text"]])[0, j]), 3),
                        "text": row["text"], "top_words": exp.as_list()})
        print(row["idx"], label, summary[-1]["top_words"][:5])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
