"""PRD §5.6 FastAPI app: triage + grounded reply draft.

  uvicorn src.api:app --port 8000        # then: python -m src.demo

Raw text never leaves this process: logs and the LLM only see pii.mask(text).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

from .coverage import routing_confidence
from .data import ASPECTS, clean_text
from .evaluate import apply_thresholds
from .hitl import compile_keywords, hitl_reasons, load_gate
from .pii import mask
from .routing import route_from_vector
from .runlog import ROOT, load_config

CFG = load_config(ROOT / "configs" / "serve.yaml")
LOG_PATH = ROOT / CFG["log_path"]


class Pipeline:
    """Real model stack. Tests replace the module-level PIPELINE with a stub exposing the same attributes."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from .data import _get_segmenter
        hcfg = load_config(ROOT / cfg["hitl_config"])
        self.thresholds, self.tau = load_gate(hcfg, ROOT)
        self.kws = compile_keywords(hcfg["risk_keywords"])
        self.segment = _get_segmenter(cfg["segmenter"])
        self.tok = AutoTokenizer.from_pretrained(ROOT / cfg["model_dir"])
        self.model = AutoModelForSequenceClassification.from_pretrained(ROOT / cfg["model_dir"]).eval()
        self.torch, self.max_length = torch, cfg["max_length"]
        self.reply_cfg = load_config(ROOT / cfg["reply_config"])
        self.reply_cfg["ollama_url"] = os.environ.get("OLLAMA_URL", self.reply_cfg["ollama_url"])  # Docker -> host
        self.retriever, self.llm_cache = None, {}  # shortcut: unbounded in-memory LLM cache; bound it if traffic grows

    def probs(self, text: str) -> np.ndarray:
        enc = self.tok(self.segment(text), truncation=True, max_length=self.max_length, return_tensors="pt")
        with self.torch.no_grad():
            return self.torch.sigmoid(self.model(**enc).logits)[0].numpy()

    def draft(self, text: str, route: dict) -> dict:
        from .reply import draft
        if self.retriever is None:  # lazy: triage-only use never loads the embedding model
            from .retrieve import Retriever
            self.retriever = Retriever(load_config(ROOT / self.reply_cfg["retrieval_config"]))
        return draft(text, route, self.retriever, self.reply_cfg, self.llm_cache)


PIPELINE: Pipeline | None = None


def get_pipeline():
    global PIPELINE
    if PIPELINE is None:
        PIPELINE = Pipeline(CFG)
    return PIPELINE


@lru_cache(maxsize=CFG["cache_size"])
def cached_probs(norm_text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in get_pipeline().probs(norm_text))


# ------------------------------------------------------------------ schemas
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=CFG["max_chars"])]


class TicketIn(BaseModel):
    text: Text


class TriageOut(BaseModel):
    aspects: dict[str, float]          # all 10 aspect probabilities
    predicted_aspects: list[str]       # above their dev-tuned thresholds
    neg_prob: float
    teams: list[str]
    priority: str
    confidence: float                  # routing-level confidence; auto-handle needs >= tau
    needs_human: bool
    hitl_reasons: list[str]
    model_version: str
    latency_ms: float


class Citation(BaseModel):
    chunk_id: str
    title: str
    text: str


class ReplyOut(TriageOut):
    reply_vi: str | None
    citations: list[Citation]


# ------------------------------------------------------------------ logic
def _triage(text: str) -> dict:
    p = get_pipeline()
    norm = clean_text(text)
    probs = np.array(cached_probs(norm))
    pred = apply_thresholds(probs[None], p.thresholds)[0]
    route = route_from_vector(pred)
    reasons = hitl_reasons(probs, p.thresholds, p.tau, norm, p.kws)
    return {"aspects": {a: round(float(probs[i]), 4) for i, a in enumerate(ASPECTS)},
            "predicted_aspects": route["aspects"], "neg_prob": round(float(probs[len(ASPECTS)]), 4),
            "teams": route["teams"], "priority": route["priority"],
            "confidence": round(float(routing_confidence(probs[None], p.thresholds)[0]), 4),
            "needs_human": bool(reasons), "hitl_reasons": reasons, "model_version": CFG["model_version"],
            "_probs": probs, "_route": route, "_norm": norm}


def _log(endpoint: str, text: str, out: dict) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "endpoint": endpoint,
           "text_masked": mask(text), **{k: v for k, v in out.items() if not k.startswith("_") and k != "citations"}}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(_app):
    get_pipeline()  # load models at startup, not on the first request
    yield


app = FastAPI(title="Vietnamese Feedback Copilot", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": CFG["model_version"]}


@app.post("/v1/triage", response_model=TriageOut)
def triage(body: TicketIn) -> dict:
    t0 = time.perf_counter()
    out = _triage(body.text)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _log("triage", body.text, out)
    return {k: v for k, v in out.items() if not k.startswith("_")}


@app.post("/v1/reply", response_model=ReplyOut)
def reply(body: TicketIn) -> dict:
    t0 = time.perf_counter()
    out = _triage(body.text)
    p = get_pipeline()
    try:
        d = p.draft(out["_norm"], out["_route"])
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        d = None  # LLM down: degrade to triage only (PRD §5.8 fallback)
    if d is None:
        reasons, reply_vi, cites = out["hitl_reasons"] + ["reply_unavailable"], None, []
    else:
        reasons = hitl_reasons(out["_probs"], p.thresholds, p.tau, out["_norm"], p.kws, guardrail_ok=d["guardrail_ok"])
        if d["llm_needs_human"]:
            reasons.append("llm_requested_human")
        r = d["reply"] or {}
        reply_vi = r.get("reply_vi")
        cites = [{"chunk_id": c, "title": d["chunks"][c]["title"], "text": d["chunks"][c]["text"]}
                 for c in r.get("cited_chunk_ids", []) if c in d["chunks"]]
    out.update(hitl_reasons=reasons, needs_human=bool(reasons), reply_vi=reply_vi, citations=cites,
               latency_ms=round((time.perf_counter() - t0) * 1000, 1))
    _log("reply", body.text, out)
    return {k: v for k, v in out.items() if not k.startswith("_")}
