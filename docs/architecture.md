# Architecture

What is built and running, end to end. PNG export: [architecture.png](architecture.png).
Everything inside the API box runs on CPU in one Docker container; the LLM runs in Ollama on the host.

```mermaid
flowchart LR
    subgraph OFF["Offline: train and tune (once per model)"]
        direction TB
        D[("UIT-ViSFD<br/>train / dev / test")] --> TR["Fine-tune PhoBERT<br/>Kaggle T4 GPU"]
        TR --> W[("model weights<br/>artifacts/")]
        TR --> TU["Tune on dev only:<br/>per-label thresholds,<br/>confidence gate tau"]
        TU --> G[("thresholds + tau<br/>runs/")]
        P[("8 policy docs<br/>fictional shop")] --> IX["Embed 25 chunks<br/>e5-small"]
        IX --> IDX[("vector index")]
    end

    subgraph API["FastAPI service (Docker, CPU)"]
        direction TB
        IN["POST /v1/triage or /v1/reply<br/>text, 1-2,000 chars"] --> N["Clean + NFC normalise"]
        N --> SEG["VnCoreNLP<br/>word segmentation"]
        SEG --> CLS["PhoBERT classifier<br/>10 aspects + NEG<br/>(LRU cache)"]
        CLS --> RT["Routing rules<br/>teams + priority"]
        CLS --> GATE{"Confidence gate<br/>+ review rules"}
        RT --> GATE
        GATE -- "confident, no rule fired" --> AUTO["Auto-handle"]
        GATE -- "low confidence, service complaint,<br/>risk keyword, no aspect" --> HQ["Human queue<br/>with reasons"]
        N --> PII["PII masking<br/>phone, e-mail, ID"]
        PII --> RET["Retrieve top-5<br/>policy chunks"]
        RT --> RET
        RET --> LLM["Draft reply, JSON, temp 0"]
        LLM --> GR{"Citation<br/>guardrail"}
        GR -- pass --> DRAFT["Draft + cited policy<br/>shown to agent"]
        GR -- "fail / LLM asks / LLM down" --> HQ
        PII --> LOG[("logs/requests.jsonl<br/>masked text only")]
    end

    W --> CLS
    G --> GATE
    IDX --> RET
    OLL["Ollama on host<br/>qwen2.5:7b-instruct"] <--> LLM
    UI["Gradio demo"] --> IN
    LOG -. "planned: drift + override monitoring" .-> MON["Monitoring"]
    D -. "dated predictions" .-> AL["Emerging-issue alert<br/>weekly mean + 2 sigma"]
```

## Where each step lives

| Step | Code | Config / data | Evidence |
|---|---|---|---|
| Clean, labels, segmentation | `src/data.py` | `configs/phobert_seg.yaml` | `runs/data_report.json` |
| Fine-tuning | `src/train.py`, `notebooks/kaggle_runner.ipynb` | `configs/phobert_seg.yaml` | `runs/phobert_seg_seed42/` |
| Thresholds | `src/tune.py` | `configs/thresholds_phobert_seg.yaml` | `runs/phobert_seg_thresholds_seed42/` |
| Routing rules | `src/routing.py` | n/a (in code) | `runs/summary.md` |
| Confidence gate | `src/coverage.py` | `configs/coverage_phobert_seg_routing.yaml` | `runs/coverage_phobert_seg_routing_seed42/` |
| Review rules | `src/hitl.py` | `configs/hitl.yaml` | `runs/hitl_rules_seed42/` |
| PII masking | `src/pii.py` | `configs/pii.yaml`, `data/eval/pii_cases.jsonl` | `runs/pii_regex_seed42/` |
| Retrieval | `src/retrieve.py` | `configs/retrieval.yaml`, `data/policies/` | `runs/retrieval_e5small_seed42/` |
| Reply + guardrail | `src/reply.py` | `configs/reply.yaml` | `runs/reply_qwen25_7b_v4_seed42/` |
| API | `src/api.py` | `configs/serve.yaml` | `tests/test_api.py` |
| Demo (inbox :7860, inspector :7861) | `src/demo.py` | `API_URL`, `DEMO_MODE` env vars | n/a |
| Container | `Dockerfile`, `docker-compose.yml` | `OLLAMA_URL` env var | n/a |
| Latency | `src/bench.py` | `configs/bench_latency.yaml` | `runs/bench_latency_seed42/` |
| Alert | `src/alerts.py` | `configs/alerts.yaml` | `runs/alerts_phobert_seg_seed42/` |

## Notes
- **Masking happens before anything leaves the classifier step.** The classifier sees the raw text inside the
  process; the log, the retriever query and the LLM prompt only see the masked text.
- **Gate values are not copied into code.** The API reads the thresholds and τ from the committed `runs/` files
  (`hitl.load_gate`), so the served gate is exactly the one evaluated in the report.
- **Dotted lines are not part of the request path.**
  - The alert runs offline on dated dataset predictions (`python -m src.alerts`). On live traffic it would read the
    request log instead.
  - Monitoring is planned only (report §7.4).
- **Not built (cut for time, PRD §9.1):** ONNX/int8 export, LLM-as-judge, the monitoring script, CI.
