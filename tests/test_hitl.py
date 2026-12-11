import numpy as np
import pytest

from src.data import LABELS
from src.hitl import compile_keywords, hitl_reasons
from src.routing import route_from_vector

T = [0.5] * 11
KW = compile_keywords(["hoàn tiền", "hoan tien", "khởi kiện", "công an"])
TAU = 0.5


def probs(**on):
    """Confident ticket: listed labels at 0.99, everything else at 0.01."""
    p = np.full(11, 0.01)
    for k, v in on.items():
        p[LABELS.index(k.replace("SER_ACC", "SER&ACC"))] = v
    return p


def test_confident_clean_ticket_is_auto():
    assert hitl_reasons(probs(BATTERY=0.99), T, TAU, "pin trâu", KW) == []


def test_low_confidence():
    assert "low_confidence" in hitl_reasons(probs(BATTERY=0.99, PRICE=0.55), T, TAU, "pin ok", KW)


def test_service_complaint():
    r = hitl_reasons(probs(SER_ACC=0.99, NEG=0.99), T, TAU, "nhân viên thái độ", KW)
    assert r == ["service_complaint"]


def test_negative_without_service_is_not_service_complaint():
    assert hitl_reasons(probs(BATTERY=0.99, NEG=0.99), T, TAU, "pin tụt nhanh", KW) == []


def test_no_aspect():
    assert "no_aspect" in hitl_reasons(probs(), T, TAU, "hello shop", KW)


def test_guardrail():
    assert hitl_reasons(probs(BATTERY=0.99), T, TAU, "pin", KW, guardrail_ok=False) == ["reply_guardrail_failed"]
    assert hitl_reasons(probs(BATTERY=0.99), T, TAU, "pin", KW, guardrail_ok=True) == []


@pytest.mark.parametrize("text,hit", [
    ("Shop hoàn tiền cho tôi", "hoàn tiền"),
    ("shop HOAN TIEN di", "hoan tien"),
    ("yêu cầu hoàn_tiền ngay", "hoàn tiền"),      # segmented text
    ("tôi sẽ khởi kiện", "khởi kiện"),
    ("báo công an", "công an"),
])
def test_risk_keywords_hit(text, hit):
    assert f"risk_keyword:{hit}" in hitl_reasons(probs(BATTERY=0.99), T, TAU, text, KW)


@pytest.mark.parametrize("text", ["sự kiện khuyến mãi", "ý kiến của mình", "công ty giao hàng"])
def test_risk_keywords_no_false_hit(text):
    assert not any(r.startswith("risk_keyword") for r in hitl_reasons(probs(BATTERY=0.99), T, TAU, text, KW))


def test_routing_rules():
    v = lambda *labs: [int(l in labs) for l in LABELS]
    assert route_from_vector(v("BATTERY", "CAMERA")) == {"aspects": ["BATTERY", "CAMERA"], "teams": ["Tech support"], "priority": "Normal"}
    assert route_from_vector(v("PRICE", "SER&ACC", "NEG"))["teams"] == ["CS/Logistics", "Sales"]
    assert route_from_vector(v("NEG"))["teams"] == ["General inbox"]
    assert route_from_vector(v("GENERAL", "NEG"))["priority"] == "High"
