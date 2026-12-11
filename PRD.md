# PRD — Vietnamese Feedback Copilot

| | |
|---|---|
| Owner | Tran Hoang Phuc |
| Builder | Claude Code (with owner sign-off at every phase gate) |
| Status | Phase 1: baseline + both PhoBERT arms measured (`runs/summary.md`); error tagging in review. 2-day reduced scope, see §9.1 |
| Purpose | Course-final AI product assignment + job-application portfolio piece (NLP/LLM) |
| Last updated | 2026-11-22 |

> **For Claude Code:** read `CLAUDE.md` first. This PRD is the source of truth for *what* to build.
> Sections marked **DECISION** need the owner's answer before you build that part.
> Sections marked **ASSUMPTION** must be labelled as assumptions in the final report, never presented as facts.

---

## 1. Problem and goal

### 1.1 Who has the problem
The customer-service (CS) team of a Vietnamese online phone retailer receives a continuous stream of
customer comments and reviews. Today an agent reads each one, decides which team should handle it
(tech support, logistics, sales, product), judges how urgent it is, and types a reply by hand.

### 1.2 What it costs (ASSUMPTION — no real company data)
We have no access to a real CS team, so the report must present cost as a **parameterised estimate**:

```
monthly triage cost = tickets/month × minutes per manual triage × agent cost per minute
monthly saving      = monthly triage cost × auto-route rate (at the chosen confidence threshold)
```
Default parameters for the report (clearly labelled "assumed", owner may change):
tickets/month = 10,000; manual triage = 1.5 min; reply drafting = 3 min.
The report shows the saving as a function of the auto-route rate, not as a single invented number.

### 1.3 Goal
A working system that, for each incoming comment:
1. detects which aspects it is about (battery, camera, service, …),
2. routes it to the right team(s) and sets priority (High if anything is negative),
3. decides whether it can be handled automatically or must go to a human,
4. drafts a reply grounded in the shop's policy documents, with citations,

exposed as an API + web demo, measured honestly, with known weaknesses documented.

### 1.4 Non-goals
- Real customer data or integration with a real ticketing system (Zendesk, Freshdesk, …).
- Training or self-hosting a large LLM.
- Multi-turn chat. One comment in → one triage result + one draft reply out.
- Per-aspect sentiment classification (priority uses a single `NEG` output; see §4.2).

---

## 2. Success metrics

### 2.1 Technical metrics (already implemented in `src/evaluate.py`)
| Component | Metric |
|---|---|
| Aspect detection | micro-F1, macro-F1, per-label P/R/F1 |
| Priority (`NEG`) | F1, and **recall** separately (missing an angry customer is the costly error) |
| Routing | team-set exact match, priority accuracy |
| End-to-end | **auto-route rate** = team set AND priority both correct |
| Retrieval | recall@k on a hand-labelled query set (Phase 2) |
| Reply | faithfulness (LLM judge + human spot check), citation validity (Phase 2) |
| Serving | p50/p95 latency on CPU, cost per request (Phase 3) |

### 2.2 Business metric — confidence-gated automation (the headline number)
Raw auto-route rate (baseline: 57.6 %) is not a usable product metric on its own, because nobody
would let a model route 100 % of tickets with ~40 % errors. The product decision is:

> *At confidence threshold τ, the system auto-handles X % of tickets with ≥ Y % routing accuracy; the rest go to a human.*

- Ticket confidence (**changed 2026-11-22, owner decision**) = **routing-level certainty**: per label, distance from its
  dev-tuned threshold scaled to [0, 1]; per team, the most certain predicted aspect (team on) or the least certain aspect
  (team off); ticket = min over the 4 teams and NEG (`src/coverage.py`, `confidence: routing`).
  The original definition, `min over the 11 labels of max(p, 1 − p)`, is kept as the "before" (`confidence: label`):
  it penalises aspect mix-ups that do not change the team and ignores the tuned thresholds.
- Report a **coverage vs. accuracy curve** (x = share auto-handled, y = auto-route accuracy on that share), tuned on **dev**, reported on **test**.
- "Good enough to use" (D5, **changed 2026-11-22 from 95 % to 90 %**): **routing accuracy ≥ 90 % on the auto-handled share** and **NEG recall ≥ 0.95 overall**. Coverage at that point is the number that goes in the slides.
  95 % was not reachable beyond ≈ 5 % coverage with either confidence definition (`runs/coverage_*`); ≈ 1/3 of sampled errors are label noise.

---

## 3. Data

| Item | Value (verified from `runs/data_report.json` / dataset README) |
|---|---|
| Source | UIT-ViSFD — https://github.com/LuongPhan/UIT-ViSFD |
| Content | 11,122 smartphone reviews from a Vietnamese e-commerce site |
| Labels | 10 aspects × 3 polarities, plus `{OTHERS}` (off-topic) |
| Official split | train 7,786 / dev 1,112 / test 2,224 (used as-is, **test is frozen**) |
| Train-test text overlap | 0 on raw text; **5 after whitespace/NFC normalisation** (`runs/data_report.json`). Keep the official split; report as minor leakage (5 / 2,224 = 0.2 %) |
| Mean aspects per comment | ≈ 3 |
| Rarest label | STORAGE: 91 train / 14 dev / 27 test (≈ 1 %) |
| Columns used | `comment`, `n_star`, `date_time`, `label` |
| License | Research use; authors ask commercial users to contact them. Raw data is never committed. |

Targets: 11 binary outputs = 10 aspects + `NEG` (any aspect Negative). `{OTHERS}` is not a target;
a comment with no aspect routes to "General inbox".

Risks to cover in the report:
- **Privacy:** reviews may contain names, phone numbers, store locations → PII masking before any LLM call or log write (§6.3).
- **Bias:** one product category (phones), one platform, review-style text rather than support tickets; brand distribution and star ratings are skewed (5-star ≈ 47 % of train). Report error rate by star rating and by length (already produced in `*_error_summary.json`).
- **Label quality:** GENERAL is vague by definition and causes the most false positives in the baseline. Hand-tag ~20–30 errors as `label noise` vs `model error` to estimate how much of the error is the labels.
- **Domain gap:** reviews ≠ tickets. State this as the main limitation; the synthetic policy corpus (§5.3) is also clearly labelled synthetic.

---

## 4. Solution and architecture

### 4.1 System diagram
```mermaid
flowchart LR
    A[Customer comment] --> B[Clean + NFC normalise]
    B --> C[PII masking]
    C --> D[Word segmentation<br/>only if seg arm wins]
    D --> E[Classifier<br/>PhoBERT ONNX int8<br/>10 aspects + NEG]
    E --> F[Routing rules<br/>teams + priority]
    E --> G{Confidence gate<br/>+ HITL rules}
    G -- confident --> H[Auto-route]
    G -- uncertain / risky --> I[Human queue]
    F --> J[Retriever<br/>policy docs, top-k]
    J --> K[LLM reply draft<br/>with citations]
    K --> L{Guardrails<br/>citation check, judge}
    L -- pass --> M[Draft shown to agent]
    L -- fail --> I
    E & K --> N[(Request log JSONL<br/>masked text only)]
    N --> O[Monitoring + emerging-issue alerts]
```

### 4.2 Components: build, fine-tune or API, and why
| Component | Choice | Why |
|---|---|---|
| Baseline classifier | TF-IDF (1–2 gram) + one-vs-rest LogReg — **done** (`src/baseline.py`) | Cheap, explainable reference point required by the brief |
| Main classifier | **Fine-tune** `vinai/phobert-base`, multi-label (sigmoid + BCE) — **code done** (`src/train.py`) | Pretrained on Vietnamese text (state of the art on several Vietnamese benchmarks in its paper), small enough for CPU serving |
| LLM classifier | **API**, zero-shot, for comparison only | Shows *when not to use an LLM*: compare F1, latency and cost per request against PhoBERT |
| Routing / priority | Plain rules — **done** (`src/routing.py`) | Business logic must be auditable and editable without retraining |
| Retriever | Multilingual embedding model + FAISS (or Chroma) | Small corpus (< 100 chunks); no need for a vector DB server |
| Reply generation | **API** LLM, temperature 0–0.3, JSON output with cited chunk ids | Generation quality matters more than control here; fine-tuning a generator is out of scope |
| Explainability | LIME on misclassified tickets — **done** (`src/explain.py`); TF-IDF top features — **done** | Required by requirement 4 |

### 4.3 Baseline and controlled experiments
- **Baseline (done, seed 42, test):** aspect micro-F1 0.8497, macro-F1 0.7727, NEG F1 0.8951, routing exact 0.6434, priority acc 0.8808, auto-route 0.5760.
- **Controlled experiment 1 (code done, run pending):** PhoBERT with vs. without word segmentation. `configs/phobert_seg.yaml` and `configs/phobert_noseg.yaml` differ only in `data.segmenter`. Seed 42 required; seeds 43–44 if GPU time allows (report mean ± std via `src/compare.py`).
- **Controlled experiment 2 (Phase 2):** the improvement in §4.5, before/after on the same model and split.

### 4.4 Model comparison table the report must contain
Same rows for all models. The LLM runs on a **fixed stratified sample of 300 test rows** (seed 42, ids saved to `runs/llm_sample_ids.json`) to control API cost; baseline and PhoBERT are also scored on those same 300 rows for a fair comparison, plus on the full test set.

| Model | micro-F1 | macro-F1 | NEG F1 | auto-route | p95 latency (CPU) | cost / 1k requests |
|---|---|---|---|---|---|---|

### 4.5 Improvement (requirement 5)
Primary: **per-label decision thresholds tuned on dev** (`evaluate.tune_thresholds` already exists but is not wired in). No retraining needed. Expected to help rare/low-recall labels (STORAGE recall 0.19, DESIGN 0.55, SER&ACC 0.66 in the baseline).
Secondary (only if time allows): BCE `pos_weight` for rare labels, one retraining run, same seed.
Report before/after on test with thresholds chosen on dev only.

---

## 5. Functional requirements

### 5.1 Classification (Phase 1 — status: code complete)
- FR-1.1 `python -m src.data report` writes label distribution. **Done.**
- FR-1.2 Baseline, PhoBERT training, evaluation, LIME, comparison table. **Done (code).**
- FR-1.3 Every run writes `runs/<run_name>_seed<seed>/` with config, env, metrics, per-label CSV, errors CSV, error summary, probabilities. **Done.**
- FR-1.4 Owner runs `notebooks/kaggle_runner.ipynb` on Kaggle (GPU T4 x2) and commits `runs/`. **Pending — verify before Phase 2.**

### 5.2 LLM zero-shot classification (Phase 2)
- FR-2.1 `src/llm_classify.py`: prompt with the 10 aspect definitions (from the UIT-ViSFD guideline wording) + NEG definition; JSON schema output `{aspects: [...], negative: bool}`; temperature 0.
- FR-2.2 Every API response cached to `runs/llm_zeroshot_<model>/responses.jsonl` keyed by row id; re-runs read the cache (reproducible, no double billing).
- FR-2.3 Record per-request latency and token counts → cost per 1k requests using the provider's published price (cite the pricing page and date in the report).
- FR-2.4 Invalid JSON is counted as an error, not silently dropped.

### 5.3 Policy corpus and retrieval (Phase 2)
- FR-3.1 `data/policies/*.md`: 8–10 short synthetic policy documents for a **fictional** shop (name it e.g. "PhoneHub VN" — never a real retailer such as those mentioned in the reviews). Topics: returns/exchange, warranty, shipping, installment payment, battery & charging care, software updates, accessories, store/service-centre process, complaint escalation, data privacy. Each file has a header stating it is synthetic.
- FR-3.2 Chunk by heading (target 150–400 words), stable chunk ids `<doc>#<n>`.
- FR-3.3 Embeddings: **DECISION D4** (default `intfloat/multilingual-e5-small`, CPU-friendly; alternative `BAAI/bge-m3`, better but heavier). Index with FAISS, persisted to `artifacts/index/`.
- FR-3.4 Retrieval query = masked comment text + predicted aspects.
- FR-3.5 Eval set `data/eval/retrieval_eval.jsonl`: 30–50 hand-written (comment → relevant chunk ids). Metric: recall@3, recall@5.

### 5.4 Reply drafting (Phase 2)
- FR-4.1 `src/reply.py`: input = masked comment + triage result + top-k chunks; output JSON `{reply_vi, cited_chunk_ids, needs_human, reason}`.
- FR-4.2 Polite Vietnamese CS register; must not promise refunds, compensation or dates not in the policy.
- FR-4.3 Guardrail 1 (automatic): every cited id must be in the retrieved set; zero citations → `needs_human`.
- FR-4.4 Guardrail 2 (evaluation, offline): LLM-as-judge scores faithfulness on 50 drafted replies; owner hand-checks ≥ 20 of them to measure judge agreement. Report hallucination rate = unsupported claims / replies.

### 5.5 Human-in-the-loop rules (Phase 2)
A ticket goes to the human queue if **any** holds:
1. ticket confidence < τ (tuned on dev, §2.2);
2. predicted NEG with SER&ACC (service complaint) — reply always needs agent approval;
3. comment mentions refund, legal action, police, consumer protection, or similar keywords (keyword list in config);
4. reply guardrail fails;
5. no aspect predicted (off-topic / unknown).

The API returns the list of triggered rules so the agent sees *why*.

### 5.6 API and demo (Phase 3)
- FR-6.1 FastAPI app `src/api/`:
  - `POST /v1/triage` `{text}` → `{aspects: {name: prob}, teams, priority, confidence, needs_human, hitl_reasons, model_version, latency_ms}`
  - `POST /v1/reply` `{text}` → triage + `{reply_vi, citations: [{chunk_id, title}], needs_human, hitl_reasons, latency_ms}`
  - `GET /health`
- FR-6.2 Pydantic request/response models; input length limit (e.g. 2,000 chars); clear 4xx errors.
- FR-6.3 Gradio (or Streamlit) demo calling the API: input box, aspect bars, team/priority badges, HITL reasons, draft reply with clickable citations, example comments from the test set.
- FR-6.4 Request log: one JSON line per request to `logs/requests.jsonl` with **masked** text, predictions, confidence, latency, model version. Never raw text.

### 5.7 Optimisation and deployment (Phase 3)
- FR-7.1 Export the chosen PhoBERT to ONNX (`optimum[onnxruntime]`), then dynamic int8 quantisation. Report F1 change (target: ≤ 0.5 pt drop in micro-F1) and latency change.
- FR-7.2 `scripts/bench_latency.py`: CPU only, 20 warm-up + 200 timed requests, batch size 1 and 16, report p50/p95 and the CPU model. Compare PyTorch FP32 vs ONNX FP32 vs ONNX int8.
- FR-7.3 In-process LRU cache keyed by hash of normalised text for triage and reply; report hit-rate assumption in cost estimate.
- FR-7.4 Cost estimate: (a) classifier on a small CPU VM per month, (b) LLM cost per reply × replies/month. Cite price sources with dates.
- FR-7.5 `Dockerfile` (python 3.11-slim, onnxruntime, no CUDA). Include a JRE **only** if the VnCoreNLP-segmented model is chosen (**DECISION D2**).
- FR-7.6 Bonus: GitHub Actions CI running `ruff` + `pytest` (unit tests for `parse_label`, routing rules, metrics, HITL rules, API with a stub model). No data download, no GPU in CI.

### 5.8 Monitoring plan (Phase 3 — document; implement the cheap parts)
| Watch | Alert when | Action |
|---|---|---|
| Predicted rate per aspect vs. training prior | relative change > 50 % over 7 days | check for drift / new product issue |
| Mean ticket confidence | drops > 0.05 week-over-week | sample and relabel; consider retraining |
| Human-queue rate | > target + 10 pt | revisit τ, inspect new patterns |
| Agent override rate (route or reply edited) | > 20 % | relabel overrides → retraining set |
| LLM error / invalid JSON rate, latency p95 | > 2 % / > SLA | fallback: triage only, no draft |
| Cost per day | > budget | tighten caching, smaller model |

Implement: a script `src/monitor.py` that reads `logs/requests.jsonl` and prints these statistics. A dashboard is optional.

---

## 6. Responsible AI (requirement 6 — optional in the brief, but in scope)
- 6.1 **Hallucination:** measured per FR-4.4; guardrails per FR-4.3.
- 6.2 **Human-in-the-loop:** rules in §5.5.
- 6.3 **PII protection:** `src/pii.py` regex masking for Vietnamese phone numbers, emails, order/ID-like numbers, before LLM calls and logging. Test on a small hand-written set of 20 strings; report precision/recall of the masker.
- 6.4 **Explainability for the agent:** demo shows per-aspect probabilities and HITL reasons; LIME examples in the report.
- 6.5 **Fairness (light):** error rate by star rating and comment length (already computed); discuss whether short/low-star comments are disadvantaged.

---

## 7. Own idea (requirement 8)
**Implement: emerging-issue alert.** UIT-ViSFD has a `date_time` column. Aggregate weekly counts of (aspect, negative) from model predictions, flag weeks where a count exceeds rolling mean + 2σ, and show detected spikes on the dataset timeline. Business value: catches a new defect (e.g. a battery problem after a firmware update) before it becomes a wave of returns.
Note: `src/data.py` currently drops `date_time`; keep it in `load_split`.

**Plan only (report):** active-learning loop — agent corrections from the request log become new labelled data; retrain monthly; uncertainty sampling picks what agents should label first.

**What's missing for real use (report):** real ticket data and labelling guideline, integration with the ticketing system, SSO/role-based access, SLA and on-call, A/B rollout (shadow mode first), legal review of PII handling under Vietnam's personal data protection rules.

---

## 8. Deliverables (from the assignment brief)
| Deliverable | Location |
|---|---|
| Public GitHub repo with all code | repo root (switch from private to public before submission) |
| README: reproduce from scratch | `README.md` |
| Architecture + end-to-end flow diagram | `docs/architecture.md` (Mermaid) + exported PNG |
| Report covering all 8 requirements | `docs/report.md` |
| Slide deck | `docs/slides/index.html`, `docs/slides/capstone.pptx` |
| 8–12 min video, pitched to company leadership: problem, solution, results, limits & risks, live demo | recorded by owner; `docs/video_script.md` written by Claude Code |

---

## 9. Phases and sign-off gates
Each phase starts with Claude Code presenting a short plan (files to create/change, interfaces, decisions needed) and **waiting for the owner's explicit approval**. Each phase ends with a demo of the exit criteria and a second approval before the next phase.

| Phase | Scope | Exit criteria |
|---|---|---|
| **1. Classification** | §5.1, §4.3 exp. 1 | `runs/` contains baseline + both PhoBERT arms (seed 42); `runs/summary.md` updated; ≥ 20 errors hand-tagged in `pattern`; README results table filled from `runs/` |
| **2. LLM + RAG + improvement** | §5.2–5.5, §4.5, §6.3 | LLM comparison table on the 300-row sample; threshold tuning before/after; policy corpus + index; retrieval recall@k; 50 replies judged + ≥ 20 hand-checked; HITL rules unit-tested; coverage-vs-accuracy curve |
| **3. Serving** | §5.6–5.8, §7 implementation | API + demo run locally via `docker compose up`; ONNX int8 F1 and latency compared; latency + cost numbers; `src/monitor.py`; emerging-issue alert plot; CI green (bonus) |
| **4. Docs & presentation** | §8 | report covers all 8 requirements with every number traceable to `runs/`; diagrams; HTML slides; video script; repo public |

### 9.1 Reduced scope — 2-day deadline (owner decision, 2026-11-22)
Gates: one owner approval at the end of each day instead of one per phase.

| Cut | Report treats it as |
|---|---|
| Extra seeds 43–44 | limitation: single seed |
| LLM zero-shot classifier (§5.2, LLM rows of §4.4) | qualitative argument only, labelled "not measured" |
| LLM-as-judge (FR-4.4 judge part) | owner hand-checks 20 replies; hallucination rate from those |
| ONNX export + int8 (FR-7.1), 3-way benchmark (FR-7.2) | serve PyTorch FP32 on CPU, measure p50/p95 once; ONNX = future work |
| `pos_weight` retraining (§4.5 secondary) | — |
| `src/monitor.py` (§5.8) | monitoring table kept as plan |
| CI (FR-7.6), Hugging Face Spaces, dashboard | — |

Shrunk: retrieval eval set 20 queries (FR-3.5); 8 policy docs (FR-3.1); unit tests for routing, HITL and PII only.
Kept: error tagging (≥ 20), threshold tuning before/after, coverage-vs-accuracy curve, PII masking, HITL rules,
policy corpus + retrieval + reply with citation guardrail, FastAPI + Gradio + Dockerfile, emerging-issue alert, report, slides, video script.

Day 1: Phase 1 close-out + Phase 2 (reduced). Day 2: Phase 3 (reduced) + Phase 4.

---

## 10. Non-functional requirements
- **Reproducibility:** fixed seeds; every experiment is a YAML in `configs/` and a folder in `runs/`; README commands rebuild everything.
- **Honesty:** every number in README/report/slides comes from a file in `runs/` (cite the path). No hand-edited metrics.
- **Security:** API keys only from environment variables / `.env` (git-ignored) / Kaggle Secrets. No raw data, model weights or secrets in git.
- **Performance targets (to verify, not promises):** triage p95 < 300 ms on a 2-vCPU machine with ONNX int8; reply p95 dominated by LLM latency, reported as measured.
- **Portability:** training on Kaggle GPU; everything else runs on CPU.

---

## 11. Open decisions (owner must answer before the relevant phase)
| ID | Decision | Options | Default if owner has no preference |
|---|---|---|---|
| D1 | LLM provider/model for classification, replies and judge | free-tier APIs (e.g. Google Gemini, Groq-hosted open models) vs paid small model (e.g. OpenAI) | **Decided 2026-11-22: local Ollama `qwen2.5:7b-instruct`** (JSON-schema output, temperature 0; no API cost). Smoke test: valid Vietnamese JSON, ~11 s/reply on RTX 4050 6 GB. Docker reaches it at `host.docker.internal:11434` |
| D2 | Segmenter at serving time | VnCoreNLP (needs Java in Docker) / underthesea (pure Python) / none | **Decided 2026-11-22: VnCoreNLP** (`py_vncorenlp`, JRE in Docker). Seg beat noseg by 2.18 pt micro-F1 (0.8958 vs 0.8740, `runs/summary.md`; 13 Nov run at `039feee`: 2.04 pt) |
| D3 | Hosting | local Docker only / Hugging Face Spaces (free CPU) | Local Docker; Spaces only if time allows |
| D4 | Embedding model | multilingual-e5-small / bge-m3 | multilingual-e5-small |
| D5 | Business thresholds | §2.2 targets | **Decided 2026-11-22: 90 %** accuracy on auto-handled share (was 95 %), NEG recall ≥ 0.95; routing-level confidence. Test: 19.3 % auto at 92.1 %, NEG recall 0.953 (`runs/coverage_phobert_seg_routing_seed42/coverage.json`) |

---

## 12. Risks
| Risk | Mitigation |
|---|---|
| LLM free-tier quota runs out mid-evaluation | 300-row sample, response cache, run evaluation once |
| Reviews ≠ tickets (domain gap) | State as main limitation; synthetic policy corpus clearly labelled |
| VnCoreNLP/Java problems on Kaggle or Docker | underthesea fallback, noted in report |
| PhoBERT tokenizer is slow (no fast tokenizer) | include tokenisation in latency benchmark; batch where possible |
| LLM-as-judge is unreliable | measure judge agreement against ≥ 20 human labels |
| Time | Cut in this order: CI → dashboard → bge-m3 → extra seeds. Never cut evaluation or error analysis |

---

## 13. Known issues in the current code (fix at the start of Phase 2)
1. `README.md` title says "Ticket Copilot"; rename to the repo name. The notebook clones into `/kaggle/working/ticket-copilot` (works, but rename for consistency).
2. `src/data.py` drops `date_time` (needed for §7).
3. `evaluate.tune_thresholds` exists but is not used by `baseline.py` / `train.py` (that's the §4.5 improvement).
4. `train.py` defaults `checkpoint_dir` / `model_dir` to Kaggle paths; local runs must override them in the config.
5. If the repo stays private, the Kaggle notebook clone cell must use a GitHub token from Kaggle Secrets (and strip it from `.git/config` after cloning).
