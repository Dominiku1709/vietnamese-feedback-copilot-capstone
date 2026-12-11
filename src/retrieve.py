"""PRD §5.3: retrieve policy chunks for a (masked) customer comment.

  python -m src.retrieve --config configs/retrieval.yaml     # recall@k on data/eval/retrieval_eval.jsonl

Chunks = `## ` sections of data/policies/*.md, id `<file stem>#<n>` (n from 1). Embeddings: e5 with the
"query: " / "passage: " prefixes, L2-normalised, cosine = dot product (numpy; 25 chunks need no FAISS).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .pii import mask
from .runlog import ROOT

# FR-3.4: the query is the masked comment + predicted aspects, in Vietnamese so e5 can use them.
ASPECT_VI = {"BATTERY": "pin", "CAMERA": "camera", "DESIGN": "thiết kế", "FEATURES": "tính năng",
             "GENERAL": "đánh giá chung", "PERFORMANCE": "hiệu năng", "PRICE": "giá",
             "SCREEN": "màn hình", "SER&ACC": "dịch vụ", "STORAGE": "bộ nhớ"}


def load_chunks(policies_dir: Path) -> list[dict]:
    chunks = []
    for f in sorted(policies_dir.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        doc_title = re.search(r"(?m)^# (.+)$", text).group(1).strip()
        for n, sec in enumerate(re.split(r"(?m)^## ", text)[1:], start=1):
            heading, _, body = sec.partition("\n")
            chunks.append({"chunk_id": f"{f.stem}#{n}", "doc": doc_title, "title": heading.strip(),
                           "text": f"{doc_title} — {heading.strip()}\n{body.strip()}"})
    return chunks


class Retriever:
    def __init__(self, cfg: dict):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(cfg["model"], device="cpu")
        self.chunks = load_chunks(ROOT / cfg["policies_dir"])
        index_dir = ROOT / cfg["index_dir"]
        digest = hashlib.sha256((cfg["model"] + json.dumps(self.chunks, ensure_ascii=False)).encode()).hexdigest()
        meta, emb = index_dir / "chunks.json", index_dir / "embeddings.npy"
        if meta.exists() and emb.exists() and json.loads(meta.read_text(encoding="utf-8"))["digest"] == digest:
            self.emb = np.load(emb)
        else:  # policies or model changed -> rebuild
            self.emb = self.model.encode([f"passage: {c['text']}" for c in self.chunks], normalize_embeddings=True)
            index_dir.mkdir(parents=True, exist_ok=True)
            np.save(emb, self.emb)
            meta.write_text(json.dumps({"digest": digest, "model": cfg["model"], "chunks": self.chunks},
                                       ensure_ascii=False, indent=1), encoding="utf-8")

    def query_text(self, comment: str, aspects: list[str] | None = None) -> str:
        q = mask(comment)  # never embed raw PII
        if aspects:
            q += " | chủ đề: " + ", ".join(ASPECT_VI[a] for a in aspects)
        return q

    def search(self, comment: str, aspects: list[str] | None = None, k: int = 5) -> list[dict]:
        q = self.model.encode([f"query: {self.query_text(comment, aspects)}"], normalize_embeddings=True)[0]
        scores = self.emb @ q
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in np.argsort(-scores)[:k]]


def recall_at(retrieved: list[str], relevant: list[str], k: int) -> float:
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def main():
    import sys
    from .runlog import load_config, make_run_dir, set_seed
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    r = Retriever(cfg)
    ids = {c["chunk_id"] for c in r.chunks}
    cases = [json.loads(l) for l in (ROOT / cfg["eval"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    for c in cases:
        assert set(c["relevant"]) <= ids, f"unknown chunk id in eval: {c['relevant']}"

    res = {"model": cfg["model"], "n_chunks": len(r.chunks), "n_queries": len(cases)}
    per_query = []
    for mode in ("comment", "comment+aspects"):
        rec = {k: [] for k in cfg["ks"]}
        for c in cases:
            got = [h["chunk_id"] for h in r.search(c["text"], c["aspects"] if mode != "comment" else None,
                                                   k=max(cfg["ks"]))]
            for k in cfg["ks"]:
                rec[k].append(recall_at(got, c["relevant"], k))
            per_query.append({"mode": mode, "text": c["text"], "relevant": c["relevant"], "top5": got})
        res[mode] = {f"recall@{k}": round(float(np.mean(v)), 4) for k, v in rec.items()}
    run_dir = make_run_dir(cfg)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(run_dir / "per_query.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in per_query)
    print(json.dumps(res, ensure_ascii=False))
    for p in per_query:
        if p["mode"] == "comment" and not set(p["top5"][:3]) & set(p["relevant"]):
            print("  miss@3:", p["text"], "| want", p["relevant"], "| got", p["top5"][:3])
    print("saved", run_dir)


if __name__ == "__main__":
    main()
