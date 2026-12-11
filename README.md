<div align="center">

# 🇻🇳 Vietnamese Feedback Copilot

**Triage and reply drafting for Vietnamese customer feedback**
PhoBERT classifier · confidence-gated automation · RAG replies with policy citations

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PhoBERT](https://img.shields.io/badge/PhoBERT-fine--tuned-FFD21E?logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-demo-F97316)
![Docker](https://img.shields.io/badge/Docker-CPU%20only-2496ED?logo=docker&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--7B-000000?logo=ollama&logoColor=white)
![Tests](https://img.shields.io/badge/tests-44%20passed-brightgreen)

<img src="docs/img/demo_inbox.png" alt="Agent inbox: a batch of comments sorted into a priority queue, with a drafted reply for the selected one" width="85%">

</div>

> The shop, **"PhoneHub VN"**, and its policies are **fictional**. Personal data (phone, e-mail, ID numbers)
> is masked before anything is logged or sent to the LLM.

**Contents:** [What it does](#what-it-does) · [Results](#headline-results) · [Quickstart](#quickstart-run-the-demo-with-docker) ·
[Reproduce](#reproduce-from-scratch) · [Data](#data-and-labels) · [Detailed results](#detailed-results) ·
[Limitations](#known-limitations) · [Layout](#repository-layout)

---

## What it does

For each comment the copilot:

| | Step | How |
|---|---|---|
| 🏷️ | **Classifies** the aspects it mentions and whether any is negative | fine-tuned PhoBERT, 10 aspects + `NEG` |
| 🧭 | **Routes** it to the right team(s) and sets priority | rules; **High** if negative |
| 🚦 | **Decides** auto-handle or human | confidence gate τ + review rules |
| ✍️ | **Drafts** a polite Vietnamese reply with citations | RAG over shop policies + local LLM |
| 📈 | **Watches** weekly complaints per aspect | alert on spikes (mean + 2σ) |

```mermaid
flowchart LR
    A[Customer comment] --> B[Mask PII]
    B --> C[PhoBERT<br/>aspects + NEG]
    C --> D[Routing<br/>team + priority]
    D --> E{Confidence gate<br/>+ review rules}
    E -- confident --> F[Auto-handle]
    E -- otherwise --> G[Human queue<br/>with reasons]
    D --> H[Retrieve top-5<br/>policy chunks]
    H --> I[Qwen2.5-7B<br/>draft reply]
    I --> J{Citation<br/>guardrail}
    J --> K[Draft + cited policy<br/>for the agent]
```

Full diagram: [docs/architecture.md](docs/architecture.md) · Write-up: [docs/report.md](docs/report.md)
(its first section maps each assignment requirement to a section) · Scope and decisions: [PRD.md](PRD.md)

### Submission: course capstone

This capstone extends the NLP module project,
[vietnamese-feedback-copilot](https://github.com/Dominiku1709/vietnamese-feedback-copilot): the same system and
results, taken further into a product proposal (agent inbox, automation share, cost assumptions, risks, rollout).

| Brief | Slides | Video script |
|---|---|---|
| [capstone.txt](docs/brief/capstone.txt) | [index.html](docs/slides/index.html) · [capstone.pptx](docs/slides/capstone.pptx) | [md](docs/video_script.md) · [docx](docs/video_script.docx) |

---

## Headline results

Test split, everything tuned on dev only. Every number comes from a file in `runs/`.

| What | Result | Source |
|---|---|---|
| Classifier, aspect macro-F1 | **0.8043** (TF-IDF baseline 0.7727) | `runs/summary.md` |
| Tickets fully correct (team + priority), no gate | 68.4% | `runs/summary.md` |
| **Auto-handled share** at the 90% accuracy target | **19.3%** (429 / 2,224), **92.1%** correct | `runs/coverage_phobert_seg_routing_seed42/coverage.json` |
| Negative tickets that slip through auto-handling | 1 of 2,224 | same file |
| Policy retrieval recall@3 / @5 (20 queries) | 0.85 / 0.975 | `runs/retrieval_e5small_seed42/metrics.json` |
| Replies passing the citation guardrail (20 test comments) | 95% | `runs/reply_qwen25_7b_v4_seed42/metrics.json` |
| Replies with no unsupported claim (hand review, same 20) | **10 / 20**; 18 unsupported claims in total | `runs/reply_qwen25_7b_v4_seed42/review.csv` |
| PII masking precision / recall (20 hand-made cases) | 1.00 / 0.87 (names not covered) | `runs/pii_regex_seed42/metrics.json` |
| Triage latency on CPU, 2 threads, p95 | 139 ms | `runs/bench_latency_seed42/metrics.json` |

> [!IMPORTANT]
> Passing the citation check is not the same as being correct. Drafts are a starting point that an agent
> must read, not replies to send as they are (see [report §4.4](docs/report.md)).

---

## Quickstart: run the demo with Docker

**Needs on the host**
- the fine-tuned weights in `artifacts/phobert_seg_seed42/` (from the Kaggle run, see step 3 below; not in git);
- the dataset in `data/raw/` (`bash scripts/download_data.sh`), used for the demo's example comments;
- for reply drafting: [Ollama](https://ollama.com) running with `ollama pull qwen2.5:7b-instruct`.
  Triage works without it; `/v1/reply` then returns triage only with `reply_unavailable`.

```bash
docker compose up --build -d
docker compose down
```

| Service | URL | What you see |
|---|---|---|
| API | http://localhost:8000/docs | `/v1/triage`, `/v1/reply` (OpenAPI) |
| **Agent inbox** | http://localhost:7860 | batch triage → priority queue → click a row for the draft |
| Model inspector | http://localhost:7861 | probabilities vs. per-label thresholds, τ, reply draft, raw JSON |

The image is CPU-only (python 3.11-slim + JRE for VnCoreNLP + CPU PyTorch). Weights, data and the Hugging
Face cache are mounted, not baked in. The container reaches Ollama on the host at `host.docker.internal:11434`.

**Example call**
```bash
curl -s localhost:8000/v1/triage -H "Content-Type: application/json" \
  -d '{"text": "Pin tụt nhanh quá, mới mua 1 tuần mà nhân viên không hỗ trợ đổi máy"}'
```
Returns aspect probabilities, predicted aspects, teams, priority, routing confidence, `needs_human` with the
reasons, and the model version. `/v1/reply` adds `reply_vi` and the cited policy chunks.

---

## Reproduce from scratch

Python ≥ 3.10. Java (JRE) for VnCoreNLP word segmentation. A Kaggle account for GPU training.

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU inference locally
pytest                                                                # 44 tests
```

<details>
<summary><b>1. Data</b>: UIT-ViSFD download and word segmentation</summary>

[UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD), not committed.
```bash
bash scripts/download_data.sh                        # -> data/raw/
python -m src.data report                            # runs/data_report.json
python -m src.data segment --segmenter vncorenlp     # -> data/processed/ (word-segmented copies)
```
`py_vncorenlp` downloads its model with `wget`. Where `wget` is missing (Windows), fetch the three
files with the `curl` lines in the [Dockerfile](Dockerfile) into `tools/vncorenlp/`.
</details>

<details>
<summary><b>2. Baseline</b>: TF-IDF + logistic regression (CPU, ~16 s)</summary>

```bash
python -m src.baseline --config configs/baseline.yaml
```
</details>

<details>
<summary><b>3. PhoBERT fine-tuning</b> (Kaggle GPU T4)</summary>

Open [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb), add `GH_TOKEN` to Kaggle Secrets
if the repo is private, turn on Internet and run all. It trains `configs/phobert_noseg.yaml` and
`configs/phobert_seg.yaml` (identical except for word segmentation) and writes `results.zip`
with `runs/` and `artifacts/`. Unzip it in the repo root: `artifacts/phobert_seg_seed42/` is the served model.

For a local smoke test only: `python -m src.train --config configs/phobert_seg.yaml --limit 64`
after pointing `checkpoint_dir` / `model_dir` in the config at local folders.
</details>

<details>
<summary><b>4. Thresholds, confidence gate and review rules</b> (CPU, uses saved dev/test probabilities)</summary>

```bash
python -m src.tune     --config configs/thresholds_phobert_seg.yaml        # per-label thresholds on dev
python -m src.coverage --config configs/coverage_phobert_seg_routing.yaml  # choose tau on dev at 90% accuracy
python -m src.hitl     --config configs/hitl.yaml                          # all review rules together
python -m src.compare                                                      # runs/summary.md
python -m src.explain  --run runs/phobert_seg_seed42 --model artifacts/phobert_seg_seed42
```
</details>

<details>
<summary><b>5. PII masking, retrieval and reply drafting</b> (Ollama running locally)</summary>

```bash
python -m src.pii      --config configs/pii.yaml          # data/eval/pii_cases.jsonl
python -m src.retrieve --config configs/retrieval.yaml    # recall@k on data/eval/retrieval_eval.jsonl
python -m src.reply    --config configs/reply_dev_v4.yaml # prompt chosen on dev (v1..v4 configs)
python -m src.reply    --config configs/reply.yaml        # 20 test comments -> review.csv
```
LLM responses are cached in each run's `responses.jsonl`, keyed by model, options and prompt, so re-runs are free.
</details>

<details>
<summary><b>6. Emerging-issue alert</b></summary>

```bash
python -m src.alerts --config configs/alerts.yaml
```
</details>

<details>
<summary><b>7. Serve and benchmark</b></summary>

```bash
uvicorn src.api:app --port 8000      # then, in another shell:
python -m src.demo                   # http://localhost:7860, agent inbox; DEMO_MODE=nlp for the model inspector
python -m src.bench --config configs/bench_latency.yaml
```
</details>

Every experiment is one YAML in `configs/` and writes `runs/<run_name>_seed<seed>/` with `config.yaml`,
`env.json` (library versions, hardware, git commit) and its metrics. Seed 42 throughout.
The git commits named in `runs/*/env.json` are in the history of the NLP module repo,
[github.com/Dominiku1709/vietnamese-feedback-copilot](https://github.com/Dominiku1709/vietnamese-feedback-copilot), where this code was developed.

---

## Data and labels

**UIT-ViSFD**: 11,122 smartphone reviews from a Vietnamese e-commerce site, 10 aspects × 3 polarities,
official split 7,786 / 1,112 / 2,224. Research use; the authors ask commercial users to contact them.

Targets (multi-label, 11 sigmoid outputs): 10 aspects + `NEG` (any aspect negative).
`{OTHERS}` (off-topic) is not a target; a comment with no aspect goes to the general inbox and to a human.

| Aspects | Team |
|---|---|
| SER&ACC | CS/Logistics |
| BATTERY, PERFORMANCE, SCREEN, CAMERA, STORAGE, FEATURES | Tech support |
| PRICE | Sales |
| DESIGN, GENERAL | Product feedback |

Priority: **High** if `NEG`, else Normal.

### Metrics

| Level | Metric | Why |
|---|---|---|
| Component | aspect micro/macro-F1, NEG F1 | multi-label and imbalanced (STORAGE ≈ 1%) |
| Business | routing exact match, priority accuracy | did the ticket reach the right team(s) at the right priority |
| Business | auto-route rate = both correct | share of tickets that would need no human fix |
| Business | **auto-handled share at ≥ 90% accuracy** | how much work the gate takes off the team while keeping quality |

---

## Detailed results

### Classification (test)
Controlled experiment: PhoBERT **with vs. without word segmentation**. The two configs differ only in
`data.segmenter`; same seed, hyper-parameters and test split.

| run | aspect micro-F1 | aspect macro-F1 | NEG F1 | routing exact | priority acc | auto-route |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg (seed 42) | 0.8497 | 0.7727 | 0.8951 | 0.6434 | 0.8808 | 0.5760 |
| PhoBERT, no segmentation (seed 42) | 0.8740 | 0.7686 | 0.9101 | 0.6920 | 0.8979 | 0.6241 |
| PhoBERT, VnCoreNLP segmentation (seed 42) | 0.8958 | 0.7938 | 0.9169 | 0.7406 | 0.9056 | 0.6736 |
| + per-label thresholds tuned on dev | **0.8965** | **0.8043** | **0.9197** | **0.7469** | **0.9069** | **0.6839** |

Source: `runs/summary.md`. Threshold 0.5 for all labels except the last row (`runs/phobert_seg_thresholds_seed42`).
One seed per run (extra seeds were cut for time, PRD §9.1), so differences under ~1 point are not established.

### Confidence-gated automation
Routing confidence = the least certain of the team and priority decisions. τ = 0.6452 is the lowest gate
whose auto-handled accuracy reaches 90% on **dev**, then applied unchanged to test.

| split | auto-handled | accuracy of auto-handled | accuracy with no gate | NEG missed in auto |
|---|---|---|---|---|
| dev | 19.1% (212) | 90.1% | 69.8% | 1 |
| test | 19.3% (429) | 92.1% | 68.4% | 1 |

<img src="runs/coverage_phobert_seg_routing_seed42/coverage_curve.png" alt="Coverage vs accuracy curve" width="60%">

Source: `runs/coverage_phobert_seg_routing_seed42/coverage.json`. With all review rules on top
(service complaints, risk keywords, no aspect) test auto-handling is 19.2% at 92.3% accuracy
(`runs/hitl_rules_seed42/metrics.json`). An earlier per-label confidence variant is in
`runs/coverage_phobert_seg_seed42`.

### Retrieval and replies
- 8 policy documents → 25 chunks, `intfloat/multilingual-e5-small`, cosine search.
  Recall@1/3/5 = 0.60 / 0.85 / 0.975 on 20 hand-labelled queries (`runs/retrieval_e5small_seed42/metrics.json`).
- Replies: `qwen2.5:7b-instruct` via Ollama, temperature 0, JSON output, prompt v4 (chosen on dev from
  `runs/reply_dev_v1..v4_seed42`). On 20 test comments: 95% pass the citation guardrail, correct greeting
  in 100%, no leaked placeholders, latency p50 6.0 s / p95 10.3 s on an RTX 4050 6 GB laptop
  (`runs/reply_qwen25_7b_v4_seed42/metrics.json`).
- Faithfulness, by hand review: 10 of 20 replies have no unsupported claim; there are 18 unsupported claims in
  total. The worst cases invert a policy condition ("after 12 months" instead of "within 12 months"). The labels
  were made by Claude with a written rubric and accepted by the owner, with a single annotator
  (`runs/reply_qwen25_7b_v4_seed42/review.csv`).

### PII masking
Regex for phone numbers, e-mails and ID-like numbers. Precision 1.00, recall 0.87 on 20 hand-made cases;
phone 6/6, e-mail 2/2, ID 5/5, **names 0/2** (`runs/pii_regex_seed42/metrics.json`).

### Emerging-issue alert
Weekly negative mentions per aspect; alert when a week exceeds the previous 8 weeks' mean + 2σ (and ≥ 3).
Against the same rule applied to gold labels on dev + test (194 weeks): precision 0.68, recall 0.67
(`runs/alerts_phobert_seg_seed42/metrics.json`).

### CPU latency (triage: segmentation + tokenisation + PhoBERT, FP32)

| threads | batch | p50 ms | p95 ms |
|---|---|---|---|
| 10 (default) | 1 | 31.3 | 64.1 |
| 2 | 1 | 65.9 | 138.8 |

Intel i7-13620H, PyTorch 2.9.1 CPU (`runs/bench_latency_seed42/metrics.json`). Batching 16 was slower per
item on this CPU. ONNX / int8 was cut for time.

---

## Known limitations
- ⚠️ **Domain gap:** these are product reviews, not support tickets. There are almost no refund, legal or
  escalation phrases, so the risk-keyword rule is barely exercised.
- ⚠️ **Only ~19% auto-handled.** At 90% accuracy the gate keeps four in five tickets for a human; the value is
  in pre-sorting and drafting, not full automation.
- ⚠️ **Reply drafts are only half faithful** (10 of 20). The citation guardrail checks that a reply cites a
  retrieved chunk, not that every claim is supported. Every draft needs an agent's review.
- **STORAGE** (≈ 1% of labels) is close to unlearnable at this data size.
- About a third of the 25 sampled classifier errors look like label noise
  (`runs/phobert_seg_seed42/test_errors.csv`).
- Names and street addresses are not masked.
- Alert counts follow review volume, not a share, so busy weeks can trigger alerts.
- The reply prompt was partly revised after reading v1 **test** replies (`runs/reply_qwen25_7b_seed42`);
  v2–v4 were compared on dev only.

---

## Repository layout
```
configs/        one YAML per experiment / service
data/policies/  fictional shop policies (RAG corpus)
data/eval/      hand-made PII and retrieval test cases
docs/           report, architecture, slides, video script and assignment brief (course capstone)
notebooks/      Kaggle training runner
runs/           committed run logs and metrics (no weights)
scripts/        data download
src/            data, baseline, train, evaluate, tune, coverage, hitl, pii, retrieve, reply,
                alerts, api, demo, bench, explain, compare, routing, runlog
tests/          pytest: PII, HITL rules, alerts, API schemas, demo queue
```
