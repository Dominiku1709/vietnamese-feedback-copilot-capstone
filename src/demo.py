"""PRD FR-6.3 Gradio demo; talks to the API over HTTP (start `uvicorn src.api:app --port 8000` first).

Two views of the same API, picked with DEMO_MODE:
  capstone (default)  agent inbox: triage a batch, queue sorted by priority, draft a reply for a chosen row
  nlp                 model inspector: per-aspect probability vs its dev-tuned threshold, confidence vs tau, raw JSON

  python -m src.demo                     # http://localhost:7860
  DEMO_MODE=nlp python -m src.demo       # same port unless GRADIO_SERVER_PORT is set (compose uses 7861)
"""
from __future__ import annotations

import os

import gradio as gr
import httpx

API = os.environ.get("API_URL", "http://localhost:8000")
MODE = os.environ.get("DEMO_MODE", "capstone")

# Two hand-written tickets that exercise the human-review rules (refund keyword, service complaint).
SYNTHETIC = [
    "Mua máy được 3 ngày pin tụt nhanh, nhân viên không cho đổi máy. Shop hoàn tiền cho tôi đi!",
    "Đặt hàng online 1 tuần rồi vẫn chưa giao, gọi tổng đài không ai nghe máy",
]
# The 20 test rows of runs/reply_qwen25_7b_v4_seed42/review.csv (first 4 are the single-ticket examples).
TEST_IDX = [184, 943, 1389, 2036, 188, 203, 424, 436, 832, 912, 958, 1011, 1120, 1221, 1474, 1580, 1700, 1729, 1802, 1918]


def examples(n: int = 4) -> list[str]:
    try:  # real reviews are read at runtime from data/raw, never copied into the repo
        from .data import load_split
        test = load_split("test")["text"]
        return SYNTHETIC + [test[i] for i in TEST_IDX[:n]]
    except Exception:
        return SYNTHETIC


def call(text: str, with_reply: bool) -> dict:
    """POST to the API; raises RuntimeError with a readable message."""
    if not text or not text.strip():
        raise RuntimeError("_Nhập một bình luận trước._")
    try:
        r = httpx.post(f"{API}/v1/{'reply' if with_reply else 'triage'}", json={"text": text}, timeout=300)
    except httpx.HTTPError as e:
        raise RuntimeError(f"**API không phản hồi** ({API}): {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"**Lỗi {r.status_code}:** {r.text}")
    return r.json()


def summary_md(d: dict) -> str:
    gate = "**Chuyển nhân viên xử lý**" if d["needs_human"] else "**Tự động xử lý**"
    reasons = ", ".join(f"`{x}`" for x in d["hitl_reasons"]) or "không có"
    return (f"{gate}\n\n| | |\n|---|---|\n| Bộ phận | {', '.join(d['teams'])} |\n"
            f"| Ưu tiên | **{d['priority']}** (P(tiêu cực) = {d['neg_prob']:.2f}) |\n"
            f"| Chủ đề | {', '.join(d['predicted_aspects']) or '—'} |\n"
            f"| Độ tin cậy định tuyến | {d['confidence']:.3f} |\n| Lý do chuyển người | {reasons} |\n"
            f"| Thời gian | {d['latency_ms']:.0f} ms · {d['model_version']} |")


def cites_md(d: dict, with_reply: bool) -> str:
    cites = "\n\n".join(f"<details><summary><b>{c['chunk_id']}</b> — {c['title']}</summary>\n\n{c['text']}\n</details>"
                        for c in d.get("citations", []))
    return cites or ("_Không có trích dẫn._" if with_reply else "_Chưa soạn trả lời._")


# ------------------------------------------------------------------ capstone: agent inbox
COLS = ["#", "Ưu tiên", "Xử lý", "Bình luận", "Bộ phận", "Lý do"]


def run_batch(block: str):
    texts = [t.strip() for t in block.splitlines() if t.strip()]
    rows, order = [], []
    for i, t in enumerate(texts):
        try:
            d = call(t, False)
        except RuntimeError as e:
            return [], str(e), []
        rows.append((d["priority"] != "High", not d["needs_human"], i, d))
    rows.sort(key=lambda r: r[:3])  # High first, then human queue, then input order
    table = []
    for _, _, i, d in rows:
        order.append(texts[i])
        table.append([i + 1, d["priority"], "Nhân viên" if d["needs_human"] else "Tự động",
                      texts[i][:90] + ("…" if len(texts[i]) > 90 else ""), ", ".join(d["teams"]),
                      ", ".join(d["hitl_reasons"]) or "—"])
    n, auto = len(rows), sum(not r[3]["needs_human"] for r in rows)
    high = sum(r[3]["priority"] == "High" for r in rows)
    stats = (f"### {n} ticket · **{auto} tự động xử lý** ({auto / n:.0%}) · **{n - auto} chuyển nhân viên** "
             f"(đã phân loại sẵn) · **{high} ưu tiên High**\n_Chọn một dòng để soạn nháp trả lời._") if n else ""
    return table, stats, order


def draft_row(order: list[str], evt: gr.SelectData):
    text = order[evt.index[0]]
    try:
        d = call(text, True)
    except RuntimeError as e:
        return str(e), "", ""
    return f"> {text}\n\n" + summary_md(d), d.get("reply_vi") or "", cites_md(d, True)


def capstone_ui():
    with gr.Tab("Hộp thư CSKH"):
        with gr.Row():
            block = gr.Textbox(label="Bình luận của khách (mỗi dòng một bình luận)", lines=8, scale=4)
            with gr.Column(scale=1):
                load = gr.Button("Nạp bình luận mẫu")
                go = gr.Button("Phân loại cả lô", variant="primary")
        stats = gr.Markdown()
        table = gr.Dataframe(headers=COLS, interactive=False, wrap=True,
                             column_widths=["4%", "7%", "9%", "42%", "18%", "20%"])
        order = gr.State([])
        with gr.Row():
            picked = gr.Markdown()
            reply = gr.Textbox(label="Nháp trả lời (nhân viên duyệt trước khi gửi)", lines=6)
        cites = gr.Markdown()
        load.click(lambda: "\n".join(examples(len(TEST_IDX))), None, block)
        go.click(run_batch, block, [table, stats, order])
        table.select(draft_row, order, [picked, reply, cites])
    with gr.Tab("Một ticket"):
        single_ui(inspect=False)


# ------------------------------------------------------------------ nlp: model inspector
def gate():
    """Per-label thresholds and tau, read from the same committed runs/ files the API uses."""
    from .hitl import load_gate
    from .runlog import ROOT, load_config
    serve = load_config(ROOT / "configs" / "serve.yaml")
    return load_gate(load_config(ROOT / serve["hitl_config"]), ROOT)


def inspect_rows(d: dict, thresholds: list[float]) -> list[list]:
    probs = list(d["aspects"].items()) + [("NEG (tiêu cực)", d["neg_prob"])]
    return [[name, round(p, 3), round(t, 2), "✔ có" if p >= t else "—"] for (name, p), t in zip(probs, thresholds)]


def single_ui(inspect: bool):
    thresholds, tau = gate() if inspect else (None, None)
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Bình luận của khách", lines=5)
            with_reply = gr.Checkbox(value=True, label="Soạn nháp trả lời (Ollama, ~10 s)")
            btn = gr.Button("Phân tích", variant="primary")
            gr.Examples(examples(), inputs=text)
        with gr.Column():
            summary = gr.Markdown()
            if inspect:
                gate_md = gr.Markdown()
                table = gr.Dataframe(headers=["Nhãn", "Xác suất", "Ngưỡng (tune trên dev)", "Dự đoán"],
                                     interactive=False)
            else:
                aspects = gr.Label(label="Xác suất theo chủ đề", num_top_classes=10)
    reply = gr.Textbox(label="Nháp trả lời", lines=5)
    cites = gr.Markdown(label="Trích dẫn chính sách")
    raw = gr.JSON(label="JSON thô từ API (output có cấu trúc)") if inspect else None

    def run(t, w):
        try:
            d = call(t, w)
        except RuntimeError as e:
            return (str(e), "", [], "", "", {}) if inspect else ({}, str(e), "", "")
        if not inspect:
            return d["aspects"], summary_md(d), d.get("reply_vi") or "", cites_md(d, w)
        side = "≥" if d["confidence"] >= tau else "<"
        verdict = "tự động xử lý" if d["confidence"] >= tau else "chuyển nhân viên (low_confidence)"
        g = (f"**Độ tin cậy định tuyến {d['confidence']:.3f} {side} τ = {tau:.4f}** → {verdict}. "
             f"τ chọn trên dev để phần tự động đạt ≥ 90% đúng.")
        return summary_md(d), g, inspect_rows(d, thresholds), d.get("reply_vi") or "", cites_md(d, w), d

    outs = [summary, gate_md, table, reply, cites, raw] if inspect else [aspects, summary, reply, cites]
    btn.click(run, [text, with_reply], outs)


TITLE = {"capstone": "Vietnamese Feedback Copilot: hộp thư CSKH",
         "nlp": "Vietnamese Feedback Copilot: soi mô hình"}
INTRO = {"capstone": "Phân loại cả lô bình luận, xếp hàng đợi theo ưu tiên, soạn nháp trả lời dựa trên chính sách của "
                     "cửa hàng **hư cấu** PhoneHub VN. Bản nháp luôn cần nhân viên duyệt.",
         "nlp": "PhoBERT (tách từ VnCoreNLP) cho xác suất 10 khía cạnh + tiêu cực; mỗi nhãn có ngưỡng riêng tune trên dev. "
                "RAG: e5-small lấy top-5 đoạn chính sách, Qwen2.5-7B tự host trả JSON có trích dẫn."}

with gr.Blocks(title=TITLE[MODE]) as demo:
    gr.Markdown(f"# {TITLE[MODE]}\n{INTRO[MODE]}")
    if MODE == "nlp":
        single_ui(inspect=True)
    else:
        capstone_ui()

if __name__ == "__main__":
    demo.launch()
