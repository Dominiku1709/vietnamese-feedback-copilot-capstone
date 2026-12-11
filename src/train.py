"""Fine-tune PhoBERT for multi-label classification (10 aspects + NEG), sigmoid + BCE.

  python -m src.train --config configs/phobert_seg.yaml [--seed 43]

Best checkpoint (by dev aspect micro-F1) is evaluated on dev and test with the
same evaluate.py as the baseline, so numbers are directly comparable.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from .data import LABELS, load_split
from .evaluate import compute_metrics, evaluate_and_save, print_headline
from .runlog import ROOT, load_config, make_run_dir, set_seed


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = [list(map(float, y)) for y in labels]  # BCE needs float targets

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def training_args(cfg: dict, out_dir: str) -> TrainingArguments:
    t = cfg["train"]
    kwargs = dict(
        output_dir=out_dir,
        learning_rate=t["lr"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"] * 2,
        num_train_epochs=t["epochs"],
        weight_decay=t["weight_decay"],
        fp16=bool(t.get("fp16", True)) and torch.cuda.is_available(),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="aspect_micro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
    )
    # Arguments renamed across transformers versions (4.x vs 5.x)
    params = {f.name for f in dataclasses.fields(TrainingArguments)}
    kwargs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = t["warmup_ratio"]
    else:  # v5: float in [0, 1) is a ratio of total steps
        kwargs["warmup_steps"] = float(t["warmup_ratio"])
    unknown = set(kwargs) - params
    if unknown:
        raise ValueError(f"TrainingArguments does not accept {unknown}; check transformers version")
    return TrainingArguments(**kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--limit", type=int, help="smoke test: use only N train/dev/test rows")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)

    seg = cfg["data"]["segmenter"]
    train, dev, test = (load_split(s, seg) for s in ("train", "dev", "test"))
    if args.limit:
        train, dev, test = (d.head(args.limit) for d in (train, dev, test))

    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        m["name"], num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})

    ds = {name: TextDataset(df["text"], df["y"], tok, m["max_length"])
          for name, df in (("train", train), ("dev", dev), ("test", test))}
    lengths = np.array([len(x) for x in tok(list(train["text"]))["input_ids"]])
    trunc_rate = float((lengths > m["max_length"]).mean())
    print(f"train token length p50={np.median(lengths):.0f} p95={np.percentile(lengths, 95):.0f} "
          f"max={lengths.max()}  truncated={trunc_rate:.2%}")

    threshold = cfg["threshold"]

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        met = compute_metrics(labels.astype(int), (sigmoid(logits) >= threshold).astype(int))
        return {k: v for k, v in met.items() if k != "per_label"}

    ckpt_dir = cfg["train"].get("checkpoint_dir", "/kaggle/working/checkpoints") + f"/{run_dir.name}"
    trainer = Trainer(model=model, args=training_args(cfg, ckpt_dir),
                      train_dataset=ds["train"], eval_dataset=ds["dev"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=hf_metrics)
    t0 = time.time()
    trainer.train()
    train_sec = time.time() - t0

    results = {"train_seconds": round(train_sec, 1), "token_truncation_rate": round(trunc_rate, 4),
               "log_history": trainer.state.log_history}
    thresholds = [threshold] * len(LABELS)
    for name, df in (("dev", dev), ("test", test)):
        logits = trainer.predict(ds[name]).predictions
        results[name] = evaluate_and_save(run_dir, name, df, sigmoid(logits), thresholds)
        print_headline(f"{cfg['run_name']} {name}", results[name])

    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    save_dir = cfg["train"].get("model_dir", str(ROOT / "artifacts")) + f"/{run_dir.name}"
    trainer.save_model(save_dir)
    tok.save_pretrained(save_dir)
    print("saved metrics to", run_dir, "| model to", save_dir)


if __name__ == "__main__":
    main()
