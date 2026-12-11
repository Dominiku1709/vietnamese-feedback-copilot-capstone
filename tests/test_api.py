"""API schema + behaviour with a stub pipeline: no model weights, Java or Ollama needed."""
import json
import urllib.error

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.data import LABELS


class Stub:
    thresholds = [0.5] * 11
    tau = 0.5
    kws = api.compile_keywords(["hoàn tiền"])

    def __init__(self, llm_down=False):
        self.llm_down = llm_down

    def probs(self, text):
        p = np.full(11, 0.01)
        p[LABELS.index("BATTERY")] = p[LABELS.index("NEG")] = 0.99
        return p

    def draft(self, text, route):
        if self.llm_down:
            raise urllib.error.URLError("ollama down")
        chunk = {"chunk_id": "pin-va-sac#1", "title": "Pin tụt nhanh", "text": "..."}
        return {"guardrail_ok": True, "llm_needs_human": False, "chunks": {"pin-va-sac#1": chunk},
                "reply": {"reply_vi": "Dạ PhoneHub VN xin lỗi anh/chị.", "cited_chunk_ids": ["pin-va-sac#1"]}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "PIPELINE", Stub())
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "requests.jsonl")
    api.cached_probs.cache_clear()
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_triage_schema_and_routing(client):
    r = client.post("/v1/triage", json={"text": "pin tụt nhanh quá"}).json()
    assert r["predicted_aspects"] == ["BATTERY"] and r["teams"] == ["Tech support"] and r["priority"] == "High"
    assert set(r["aspects"]) == set(LABELS[:-1]) and r["needs_human"] is False and r["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {"text": "x" * 2001}, {}, {"txt": "a"}])
def test_bad_input_is_422(client, payload):
    assert client.post("/v1/triage", json=payload).status_code == 422


def test_risk_keyword_goes_to_human(client):
    r = client.post("/v1/triage", json={"text": "pin lỗi, shop hoàn tiền cho tôi"}).json()
    assert r["needs_human"] and "risk_keyword:hoàn tiền" in r["hitl_reasons"]


def test_reply_with_citations(client):
    r = client.post("/v1/reply", json={"text": "pin tụt nhanh"}).json()
    assert r["reply_vi"] and r["citations"][0]["chunk_id"] == "pin-va-sac#1"


def test_reply_degrades_when_llm_down(client, monkeypatch):
    monkeypatch.setattr(api, "PIPELINE", Stub(llm_down=True))
    r = client.post("/v1/reply", json={"text": "pin tụt nhanh"})
    assert r.status_code == 200 and r.json()["reply_vi"] is None and "reply_unavailable" in r.json()["hitl_reasons"]


def test_log_has_masked_text_only(client):
    client.post("/v1/triage", json={"text": "gọi tôi 0912345678 nhé, pin lỗi"})
    line = json.loads(api.LOG_PATH.read_text(encoding="utf-8").splitlines()[-1])
    assert "0912345678" not in json.dumps(line) and "[PHONE]" in line["text_masked"]
