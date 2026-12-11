# Vietnamese Feedback Copilot: project report

Triage and grounded reply drafting for Vietnamese customer feedback.
Course final project. Code, configs and run logs are in this repository; scope and decisions are in [PRD.md](../PRD.md).

**How to read the numbers.** Every metric below comes from a file in `runs/`, cited next to it. All tuning
(thresholds, the confidence gate τ, prompt choice) was done on the **dev** split; **test** was used only for
reporting, with one exception stated in §4.4. Figures marked **ASSUMPTION** are not measured.
One seed (42) per run, so differences below about 1 point are not established.

## Requirement map

This repository is submitted for the course capstone.

**Course capstone** ([capstone.txt](brief/capstone.txt); slides `docs/slides/index.html` (PowerPoint: `capstone.pptx`), script `docs/video_script.md`):

| # | Requirement | Section |
|---|---|---|
| 1 | Problem and business value | §1 |
| 2 | Data | §2 |
| 3 | Solution: baseline, fine-tuned model, LLM + RAG | §3 |
| 4 | Evaluation, error analysis, explainability | §4 |
| 5 | Improvement | §5 |
| 6 | Responsible AI (optional) | §6 |
| 7 | Deployment and operation: API, demo, latency, cost, optimisation, monitoring | §7 |
| 8 | Own idea and the plan for real use | §8, §9 |

---

## 1. Problem and business value

**Who has the problem.** A Vietnamese online phone retailer's customer-service team receives a steady stream of
comments. An agent reads each one, decides which team should handle it (tech support, logistics, sales, product),
judges urgency, and types a reply.

**What the system does.** For each comment it detects the aspects mentioned (battery, camera, service, …) and whether
any is negative; routes it to team(s) with a priority; decides whether it can be handled automatically or needs a
human, and says why; and drafts a reply grounded in the shop's policy documents, with citations.

**The product decision.** A model that routes every ticket is wrong on about a third of them (68.4% fully correct on
test, `runs/summary.md`). No team would accept that. The usable claim is:

> At confidence gate τ = 0.6452 (chosen on dev), the system auto-handles **19.3%** of test tickets with **92.1%**
> routing-and-priority accuracy. The other 80.7% go to an agent, pre-sorted and with a draft reply.
> (`runs/coverage_phobert_seg_routing_seed42/coverage.json`)

**What it is worth (ASSUMPTION).** There is no real company data, so the saving is a formula with assumed inputs
(PRD §1.2): 10,000 tickets a month and 1.5 minutes of manual triage per ticket.

```
triage hours saved / month = tickets/month × auto-handled share × 1.5 min / 60
```

| auto-handled share | triage hours saved / month (assumed inputs) |
|---|---|
| 10% | 25.0 |
| **19.3% (measured on test)** | **48.2** |
| 30% | 75.0 |

Multiply by the agent's hourly cost for a money figure. Time saved by the reply drafts is **not** claimed: nobody
measured how long an agent takes to check and edit a draft.

---

## 2. Data

| Item | Value | Source |
|---|---|---|
| Dataset | UIT-ViSFD: smartphone reviews from a Vietnamese e-commerce site, 10 aspects × 3 polarities | [GitHub](https://github.com/LuongPhan/UIT-ViSFD) |
| Size, official split (kept unchanged) | train 7,786 / dev 1,112 / test 2,224 | `runs/data_report.json` |
| Mean aspects per comment (train) | 3.07 | same |
| Rarest label | STORAGE: 91 train / 27 test (1.2% of train comments) | same |
| Comments with no aspect (train) | 1.5% | same |
| Star ratings (train) | 5★ 3,670 of 7,786 (47%); 1★ 1,271 | same |
| Length, train (characters) | median 128, p95 342, max 843 | same |
| Train–test duplicates | 0 on raw text; 5 after whitespace/Unicode normalisation (0.2% of test), kept and reported | same |

**Targets.** 11 sigmoid outputs: the 10 aspects plus `NEG` (any aspect negative). Per-aspect sentiment is not
predicted; priority only needs "is anything negative". `{OTHERS}` (off-topic) is not a target; a comment with no
aspect goes to the general inbox and to a human.

**Class imbalance and how it is handled.** Label rates in train range from GENERAL 62.5% to SCREEN 12.2% and
STORAGE 1.2%; NEG is balanced at 55.3% (`runs/data_report.json`, `label_rate`). What was done, and why:
- The official split is kept as is, with no resampling, so dev and test keep the real distribution and stay
  comparable with other work on UIT-ViSFD.
- Macro-F1 is reported next to micro-F1, so a rare label counts as much as a common one (micro-F1 is dominated by
  GENERAL, PERFORMANCE and BATTERY).
- Per-label decision thresholds are tuned on dev (§5). This is the main counter-measure: rare labels get a lower
  threshold (STORAGE 0.25, SER&ACC 0.30) without retraining.
- **No data augmentation.** The common labels already have thousands of examples. For the rare ones, Vietnamese
  augmentation (back-translation, synonym swap) can change which aspect a sentence is about, and the gain would have
  to be checked by hand. Class weights (`pos_weight` in the BCE loss) were planned but cut for time (PRD §9.1).
  STORAGE is still not learned (F1 0.04, §5), so targeted augmentation or class weights for it is the next step.

**Text processing.** Unicode NFC, case kept (PhoBERT is cased), word segmentation with VnCoreNLP for PhoBERT (§4.1).
PII is masked before any log write or LLM call (§6).

**Routing rules** (plain code in `src/routing.py`, so the business can change them without retraining):
SER&ACC → CS/Logistics; BATTERY, PERFORMANCE, SCREEN, CAMERA, STORAGE, FEATURES → Tech support; PRICE → Sales;
DESIGN, GENERAL → Product feedback. Priority is High if `NEG`.

**Licence.** Research use; the authors ask commercial users to contact them. Raw data is never committed.

**Known data issues.** These are product reviews, not support tickets (§9). GENERAL is vague by definition. About a
third of sampled model errors look like annotation noise (§4.3).

---

## 3. Solution

![architecture](architecture.png)
*(Diagram source: [architecture.md](architecture.md).)*

| Component | Choice | Why |
|---|---|---|
| Baseline | TF-IDF (1–2-grams) + one-vs-rest logistic regression (`src/baseline.py`) | cheap, explainable reference |
| Main classifier | **fine-tuned** `vinai/phobert-base`, multi-label (sigmoid + BCE) (`src/train.py`) | pretrained on Vietnamese; small enough for CPU serving |
| Word segmentation | VnCoreNLP (`py_vncorenlp`) | won the controlled experiment (§4.1) |
| Routing / priority | rules (`src/routing.py`) | auditable, editable |
| Confidence gate + review rules | `src/coverage.py`, `src/hitl.py` | decides auto vs human, and explains why |
| PII masking | regex (`src/pii.py`) | runs before any log write or LLM call |
| Retrieval | `intfloat/multilingual-e5-small`, cosine over 25 chunks (`src/retrieve.py`) | small CPU model; 25 chunks need no vector DB |
| Reply drafting | **local LLM** `qwen2.5:7b-instruct` via Ollama, JSON output, temperature 0 (`src/reply.py`) | no API cost and no customer text leaves the machine |
| Serving | FastAPI + Gradio + Docker (`src/api.py`, `src/demo.py`) | see §7 |

**Fine-tuning setup** (`configs/phobert_seg.yaml`): max length 256, lr 2e-5, batch 16 per GPU on Kaggle T4 × 2,
5 epochs, warm-up 10%, weight decay 0.01, fp16. Training took 535 s; no comment was truncated
(`runs/phobert_seg_seed42/metrics.json`).

**LLM input and output control** (`src/reply.py`, `configs/reply.yaml`). No fine-tuning; the "training" is the
prompt and the checks around it:
- input: masked comment, triage result (aspects, teams, priority) and the top-5 retrieved policy chunks with their ids;
- a Vietnamese system instruction with numbered rules (use only the given policy, cite chunk ids, never promise
  refunds, compensation or dates, set `needs_human` for refund demands or legal threats); zero-shot, no few-shot examples;
- output forced to a JSON schema through Ollama's `format` parameter; temperature 0 and a fixed seed;
- a code check after every call: the citation guardrail (§4.4, `check_guardrail`); invalid JSON or a failed check
  sends the ticket to a human. Greeting and placeholder leaks are measured in evaluation runs only, not checked
  when serving;
- in evaluation runs every response is cached to `responses.jsonl` in the run folder, so reruns are reproducible.

**Policy corpus.** Eight synthetic policy documents for the fictional shop "PhoneHub VN" (`data/policies/`):
returns, warranty, shipping, price and instalments, battery and charging, software, complaints, data privacy.
Each is split by heading into chunks with stable ids `<doc>#<n>`, 25 in total.

**Why not an LLM for classification too.** A zero-shot LLM classifier was planned as a comparison but cut for time
(PRD §9.1), so it is **not measured**. The argument for the fine-tuned model is about cost and speed, not accuracy:
PhoBERT triages a comment in about 66 ms on 2 CPU threads (§7.2), while the same 7B LLM takes about 6 s per reply on a
laptop GPU (§4.4). Whether an LLM would classify better is untested.

---

## 4. Evaluation

### 4.1 Model comparison (test, 2,224 comments)

| run | aspect micro-F1 | aspect macro-F1 | NEG F1 | routing exact | priority acc | auto-route |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.8497 | 0.7727 | 0.8951 | 0.6434 | 0.8808 | 0.5760 |
| PhoBERT, no segmentation | 0.8740 | 0.7686 | 0.9101 | 0.6920 | 0.8979 | 0.6241 |
| PhoBERT, VnCoreNLP segmentation | 0.8958 | 0.7938 | 0.9169 | 0.7406 | 0.9056 | 0.6736 |
| + per-label thresholds tuned on dev (§5) | **0.8965** | **0.8043** | **0.9197** | **0.7469** | **0.9069** | **0.6839** |

Source: `runs/summary.md`. *Auto-route* = team set **and** priority both correct.

**Controlled experiment: word segmentation.** `configs/phobert_seg.yaml` and `configs/phobert_noseg.yaml` differ
only in `data.segmenter`. Segmentation adds 2.2 points micro-F1 (0.8740 → 0.8958) and 4.9 points auto-route
(0.6241 → 0.6736). PhoBERT was pretrained on word-segmented text, so this is expected. The cost is a Java dependency
at serving time.

**Per label** (`runs/*/test_per_label.csv`): PhoBERT beats the baseline on every label except STORAGE, where it
predicts nothing at threshold 0.5 (F1 0.00 vs the baseline's 0.30). With 91 training examples the fine-tuned model
never becomes confident about STORAGE; the bag-of-words model latches on to explicit words such as "bộ nhớ".
The weakest of the other labels after tuning: SCREEN 0.81, SER&ACC 0.85, DESIGN 0.85.

### 4.2 Confidence-gated automation (the business metric)

Ticket confidence is **routing-level**: for each label, how far its probability is from its dev-tuned threshold,
scaled to [0, 1]; for each team, the most certain of its predicted aspects (team on) or the least certain of its
aspects (team off); the ticket takes the minimum over the 4 teams and `NEG`. τ is the lowest gate whose auto-handled
accuracy reaches 90% on **dev**, then applied unchanged to test.

| split | auto-handled | accuracy of auto-handled | accuracy without a gate | negative tickets auto-handled by mistake |
|---|---|---|---|---|
| dev | 19.1% (212) | 90.1% | 69.8% | 1 |
| test | 19.3% (429) | 92.1% | 68.4% | 1 |

Source: `runs/coverage_phobert_seg_routing_seed42/coverage.json`; curve: `coverage_curve.png` in the same folder.

![coverage vs accuracy](../runs/coverage_phobert_seg_routing_seed42/coverage_curve.png)

- **Why routing-level confidence.** The first definition, the least confident of all 11 labels, penalises aspect
  mix-ups that don't change the team. At the same 90% target it auto-handled only 12.0% of test tickets, at 91.0%
  accuracy (`runs/coverage_phobert_seg_seed42/coverage.json`).
- **Why 90% and not 95%.** The PRD started at 95%. No gate reached it beyond about 5% coverage with either
  definition, so the owner lowered the target to 90% (PRD §11, D5).
- **Safety.** The model's NEG recall is 0.953. Since every ticket outside the auto share is seen by a human, only
  1 negative test ticket is auto-handled without anyone reading it, so negatives reach a person at a rate of 0.9992
  (same file).

### 4.3 Error analysis

Ticket-level errors (team or priority wrong) after thresholds: 703 of 2,224
(`runs/phobert_seg_thresholds_seed42/test_error_summary.json`).

| slice | error rate |
|---|---|
| < 100 characters | 22.9% (n = 529) |
| 100–200 | 31.2% (n = 1,186) |
| 200–400 | 41.9% (n = 449) |
| ≥ 400 | 40.0% (n = 60) |
| 1★ | 40.5% (n = 388) |
| 5★ | 29.2% (n = 1,000) |
| comments with no gold aspect | 78.4% (n = 37) |

Long comments mention more aspects, so there are more ways to get the team set wrong. 1★ comments mix complaints
about the product and the shop. GENERAL is the label most often both missed (132) and over-predicted (136).
Priority errors: 58 missed negatives, 149 false alarms (same file). False alarms are the cheaper mistake: an
over-prioritised ticket costs an agent a look, while a missed angry customer can escalate.

**Hand-tagged errors.** 25 misrouted test tickets from `runs/phobert_seg_seed42/test_errors.csv`, `pattern` column
(tags proposed by Claude, confirmed by the owner):

| tag | count |
|---|---|
| label noise (gold label contradicts the text) | 8 |
| GENERAL boundary (overall-verdict phrases tagged inconsistently) | 7 |
| model error (clear aspect missed or invented) | 4 |
| implicit aspect (e.g. a discount mentioned = PRICE) | 3 |
| mixed sentiment netted by the annotator | 2 |
| aspect confusion | 1 |

Only 4 of 25 are clear model mistakes. Label noise and the vague GENERAL boundary account for 15 of 25, which is why
95% accuracy was out of reach (§4.2).

### 4.4 Retrieval and reply drafting

**Retrieval** (`runs/retrieval_e5small_seed42/metrics.json`, 20 hand-written queries in `data/eval/retrieval_eval.jsonl`):

| query | recall@1 | recall@3 | recall@5 |
|---|---|---|---|
| comment only | 0.60 | 0.85 | 0.975 |
| comment + aspects (used in serving) | 0.60 | 0.875 | 0.95 |

The eval passes hand-labelled aspects; serving passes predicted ones, so served recall may be slightly lower.
The returns chunk `doi-tra#4` appears in the top 5 for 19 of 20 queries (`per_query.jsonl`). It is a generic
"how returns work" section and acts as a hub. Top-5 retrieval (`top_k: 5` in `configs/reply.yaml`) covers for this.

**Reply drafting.** The LLM receives the masked comment, the triage result and the top-5 chunks, and returns JSON
`{reply_vi, cited_chunk_ids, needs_human, reason}`. The citation guardrail rejects a reply that cites a chunk that
was not retrieved, or that cites nothing when a citation is required.

Prompt choice on dev (12 comments each, `runs/reply_dev_v*_seed42/metrics.json`):

| prompt | change (comments in `src/reply.py`) | guardrail pass | correct greeting | placeholder leak | latency p50 |
|---|---|---|---|---|---|
| v1 | first version, citation always required | 100% | 83% | 0% | 6.7 s |
| v2 | classify praise / complaint / question first; fixed "anh/chị"; no policy padding on praise | 92% | 42% | 0% | 5.5 s |
| v3 | v2 + fixed opening line; mask tokens are not policy ids | 100% | 100% | 25% | 6.1 s |
| **v4 (chosen)** | v3, but the mask-token rule is added only when the comment contains a mask | 100% | 100% | 0% | 6.0 s |

*Placeholder leak* = the reply repeats a mask token such as `[PHONE]` to the customer. Lesson from v3: naming
`[PHONE]` in the instructions made the model copy it into replies as if it were a phone model, so v4 shows that rule
only when it is needed.

Test, prompt v4, 20 fixed test comments (`runs/reply_qwen25_7b_v4_seed42/metrics.json`): guardrail pass 95% (one
reply with no citation), correct greeting 100%, no placeholder leaks, 1.2 citations per reply, latency p50 6.0 s /
p95 10.3 s (first uncached call, RTX 4050 6 GB laptop).

**Faithfulness: hand review of the same 20 replies** (`runs/reply_qwen25_7b_v4_seed42/review.csv`).

*Rubric.* Split each reply into claims and ignore greetings, thanks and apologies. A claim counts as **unsupported** if
neither the cited policy text nor the customer's comment supports it. That includes misreading the customer, advice
not in the cited text, and promises. A reply is **faithful** if it has no unsupported claim.

*Who labelled it.* Claude (the coding assistant) applied the rubric. The owner reviewed and accepted the labels.
There was one annotator and no agreement check, so treat the figures as indicative.

| measure | result |
|---|---|
| faithful replies (no unsupported claim) | **10 / 20 (50%)** |
| unsupported claims | **18**, i.e. 0.9 per reply |
| tone acceptable | 20 / 20 |

Kinds of unsupported claim (counts from the `notes` column):

| kind | claims |
|---|---|
| misreads the customer (e.g. "used for 7 days" when the customer said months) | 7 |
| advice or a condition not in the cited policy | 7 |
| **policy condition inverted** ("battery under 80% **after** 12 months is replaced free"; the policy says **within** the first 12 months) | 3 |
| promise not in the policy ("we will contact you") | 1 |

Inverted conditions are the most harmful kind, because they misstate a customer's warranty rights. They appeared in
2 replies (test_idx 1474, 1918), both on the same battery chunk.

What this means:
- **Citation is not a fact check.** 95% of replies pass the guardrail, but only 50% are faithful.
- **The reply-level checks do not catch these errors.** The guardrail and the LLM's own `needs_human` flag left 5 of
  the 20 replies without a review reason (`needs_human` = False), and 3 of those 5 contain unsupported claims.
- **Every draft must be read by an agent before sending.** This holds even when the ticket itself is auto-routed.
- **Next steps:** an automatic claim check, either an NLI model or an LLM judge calibrated against these 20 labels,
  and prompt work on time conditions. These are left as future work (§9).

**Test-set exception.** Prompt v1 was first run on the test sample (`runs/reply_qwen25_7b_seed42`), and reading
those replies motivated v2. v2–v4 were then compared on dev only. The v4 test numbers are therefore not fully clean.

### 4.5 Explainability

- **LIME** on misclassified test tickets (`runs/phobert_seg_seed42/lime/*.html`, summary in `summary.json`).
  Example: a comment summing up a phone as "ổn trong tầm giá" got GENERAL with p = 0.72. LIME puts the most weight
  on "ổn" (+0.30) and "Nói_chung" (+0.13), the overall-verdict cue the GENERAL boundary errors in §4.3 hinge on.
- **Baseline top features** (`runs/baseline_tfidf_lr_seed42/top_features.json`) are sensible:
  BATTERY ← "pin", "sạc", "trâu", "tụt"; CAMERA ← "camera", "chụp", "cam", "ảnh".
- **For the agent:** the API returns all aspect probabilities, the routing confidence and the list of triggered
  review rules (`hitl_reasons`), and the demo shows them next to the draft with its cited policy text.

---

## 5. Improvement: per-label thresholds tuned on dev

Instead of 0.5 for every label, each label gets the threshold that maximises its F1 on dev
(`src/tune.py`, `configs/thresholds_phobert_seg.yaml`). No retraining is needed.
Thresholds chosen: SER&ACC 0.30, STORAGE 0.25, DESIGN 0.35, NEG 0.40, GENERAL 0.60, … (full list in
`runs/phobert_seg_thresholds_seed42/metrics.json`).

| test | before (0.5) | after (dev-tuned) |
|---|---|---|
| aspect macro-F1 | 0.7938 | **0.8043** |
| aspect micro-F1 | 0.8958 | 0.8965 |
| NEG recall | 0.9324 | **0.9533** |
| SER&ACC recall | 0.740 | 0.835 |
| DESIGN recall | 0.754 | 0.824 |
| auto-route | 0.6736 | 0.6839 |

Sources: `runs/phobert_seg_thresholds_seed42/metrics.json` (`before` / `test`),
`runs/phobert_seg_seed42/test_per_label.csv`, `runs/phobert_seg_thresholds_seed42/test_per_label.csv`.

The gain is mostly recall on under-predicted labels, which matters most for routing to CS/Logistics (SER&ACC) and
for not missing negatives. STORAGE stays unusable (F1 0.04): no threshold fixes a label the model never learned.
The planned second improvement, class weights for rare labels, was cut for time.

---

## 6. Responsible AI

**Human in the loop** (`src/hitl.py`, `configs/hitl.yaml`, unit tests in `tests/test_hitl.py`). A ticket goes to a
human if any rule fires, and the API returns which ones:

| rule | test trigger rate |
|---|---|
| `low_confidence`: routing confidence < τ | 80.7% |
| `service_complaint`: NEG + SER&ACC; reply always needs approval | 10.8% |
| `no_aspect`: off-topic or unknown | 1.5% |
| `risk_keyword`: refund, lawsuit, police, press, consumer protection, … | 0.09% (2 tickets, "báo chí") |
| `reply_guardrail_failed`, `llm_requested_human`, `reply_unavailable` | at reply time |

With all rules on, test auto-handling is 19.15% at 92.25% accuracy (`runs/hitl_rules_seed42/metrics.json`).
The risk-keyword rule barely fires because reviews rarely threaten legal action; real tickets would.

**Hallucination.** The citation guardrail (§4.4) is automatic. It checks that a reply cites a retrieved policy
chunk; it does **not** check that every sentence is supported by that chunk. The prompt forbids promising refunds,
compensation or dates not in the policy. The hand review (§4.4) found 10 of 20 drafts fully supported. So drafts are
a starting point for an agent and are never sent automatically.

**Deliberate deviation from the PRD.** FR-4.3 says zero citations → human, always.
`configs/reply.yaml` sets `require_citation: negative_only`: a positive thank-you reply without a citation is
allowed; negative (High-priority) replies must cite. From prompt v2 on, praise gets a short thank-you with no
policy, because v1 padded praise replies with policy text (prompt notes in `src/reply.py`).

**PII protection** (`src/pii.py`, tested in `tests/test_pii.py`). Phone numbers, e-mails and ID-like numbers are
replaced with `[PHONE]`, `[EMAIL]`, `[ID]` before the text is logged or sent to the LLM. The request log stores
masked text only. On 20 hand-written cases with 15 entities (`data/eval/pii_cases.jsonl`,
`runs/pii_regex_seed42/metrics.json`):

| type | found |
|---|---|
| phone | 6/6 |
| e-mail | 2/2 |
| ID | 5/5 |
| **person name** | **0/2** |
| overall | precision 1.00, recall 0.87 |

Names are not masked; a Vietnamese NER model would be needed. Street addresses are not masked either. The reply
review found one test comment containing a store address that reached the LLM unmasked
(test_idx 1700 in `runs/reply_qwen25_7b_v4_seed42/review.csv`). A scan of the dataset found 3 phone-like and
1 ID-like strings in train, none in dev or test (counts only, same file). Early tuning patterns flagged prices and
benchmark scores as IDs; those false positives were fixed and added as tests. The LLM runs locally, so no customer
text is sent to a third-party API.

**Fairness (light).** Error rates are higher for 1★ (40.5%) than 5★ (29.2%) comments, and for long ones (§4.3).
The customers who are angriest and write the most get worse automatic routing. Whether the confidence gate sends
these slices to a human more often was not measured. It should be checked before go-live.

**Synthetic content.** The shop and every policy are fictional and labelled as synthetic in each file. No real
retailer's name or branding is used in the policies or prompts. Customers do sometimes name real stores, and the
LLM can repeat that name in a draft (test_idx 1700). An agent should catch this before sending.

---

## 7. Deployment

### 7.1 Serving
- **API** (`src/api.py`): `POST /v1/triage`, `POST /v1/reply`, `GET /health`. Pydantic request and response models;
  input 1–2,000 characters, otherwise HTTP 422. Responses include `model_version`
  (`phobert_seg_seed42@34c4213+dev-thresholds`) and `latency_ms`. An in-process LRU cache keyed on normalised text
  serves repeated comments. API schemas are unit-tested with a stub model (`tests/test_api.py`).
- **Fallback:** if the LLM is unreachable, `/v1/reply` returns the triage with `reply_unavailable` instead of failing.
- **Demo** (`src/demo.py`): two Gradio views over the same HTTP API, chosen with `DEMO_MODE`.
  - **Agent inbox** (default mode, port 7860): triage a batch, sort the queue High first, show auto vs human with the
    review reasons, and draft a reply for a chosen row with its cited policy text.
  - **Model inspector** (`nlp`, port 7861): each aspect's probability next to its dev-tuned threshold, routing
    confidence against τ, and the raw JSON response.
- **Docker** (`Dockerfile`, `docker-compose.yml`): python 3.11-slim, JRE for VnCoreNLP, CPU-only PyTorch; image
  652 MB compressed, 2.87 GB unpacked on disk (`docker image inspect` / `docker images`). Weights, data and the Hugging Face cache are mounted, not baked in. Ollama runs on the host. Checked
  end-to-end with `docker compose up` (health, triage, reply with citations, demo page, masked log).

### 7.2 Latency (CPU, PyTorch FP32; segmentation + tokenisation + model)

| threads | batch | p50 ms | p95 ms | items/s |
|---|---|---|---|---|
| 10 (default) | 1 | 31.3 | 64.1 | 28.0 |
| 2 | 1 | 65.9 | 138.8 | 13.4 |
| 2 | 16 | 104.2 per item | — | 9.4 |

Intel i7-13620H, 20 warm-up + 200 timed requests drawn from test comments (`runs/bench_latency_seed42/metrics.json`).
The PRD target, p95 < 300 ms on 2 vCPUs, is met without ONNX. Batching hurts here because padding to the longest
comment wastes work. ONNX/int8 export was cut for time and is future work.

Reply latency is dominated by the LLM: p50 6.0 s, p95 10.3 s on an RTX 4050 6 GB laptop (§4.4).

### 7.3 Cost (ASSUMPTION except where cited)
- **Classifier.** At 13.4 comments/s on 2 threads (measured), 10,000 tickets a month (assumed) needs about
  12 minutes of CPU time a month. A single small CPU machine is enough; the cost is whatever the smallest VM costs.
  No price was looked up, so none is quoted.
- **LLM.** No API fees: the model runs locally. At about 6 s per reply (measured p50), 10,000 replies a month
  (assumed) needs about 17 GPU-hours a month. The cost is the GPU machine; hosting price not quoted for the same
  reason.
- **Caching.** Repeated comments are served from the LRU cache and the LLM response cache. No hit rate is assumed;
  it should be measured from the request log in production.

### 7.4 Monitoring plan (documented, not implemented: `src/monitor.py` was cut, PRD §9.1)
Every request already writes one masked JSON line to `logs/requests.jsonl` with predictions, confidence, review
reasons, latency and model version, so all of these can be computed from it:

| watch | alert when | action |
|---|---|---|
| predicted rate per aspect vs training prior | relative change > 50% over 7 days | check for drift or a new product issue (§8) |
| mean ticket confidence | drops > 0.05 week over week | sample and relabel; consider retraining |
| human-queue rate | > target + 10 points | revisit τ, inspect new patterns |
| agent override rate (route or reply edited) | > 20% | turn overrides into training labels |
| LLM invalid-JSON rate, p95 latency | > 2% / > SLA | fall back to triage only |

---

## 8. Own idea: emerging-issue alert

**Idea.** UIT-ViSFD has a timestamp per review. Count negative mentions per aspect per week from the model's
predictions and raise an alert when a week exceeds the previous 8 weeks' mean + 2σ (and at least 3 mentions).
The value: catch a new defect, such as a battery problem after a firmware update, before it becomes a wave of returns.

**How it is scored.** Apply the same rule to the gold labels and treat gold alerts as the truth. This measures
whether model predictions are good enough to drive the alert, not whether the alerts are real incidents.

| | value |
|---|---|
| comments (dev + test) | 3,336, of which 2,970 dated; 366 with relative dates (no absolute week) dropped |
| weeks | 194 (2016-12 → 2020-08), median 2 comments a week |
| alerts from predictions / from gold / both | 75 / 76 / 51 |
| precision / recall vs gold | 0.68 / 0.67 |

Source: `runs/alerts_phobert_seg_seed42/metrics.json`; list in `alerts.csv`; plot below.

![alerts timeline](../runs/alerts_phobert_seg_seed42/alerts_timeline.png)

**Limitations.** With a median of 2 comments a week, most alerts are small-number effects. Counts follow review volume,
so a busy week can alert without any real problem. A rate (share of negative mentions) or a minimum volume would be
better with real traffic.

**Planned, not built: active learning.** Agent corrections in the request log become labelled data. Retrain monthly;
use uncertainty sampling to pick which tickets agents should label first.

---

## 9. Limitations and what real use would need

1. **Domain gap, the main limitation.** These are public product reviews, not support tickets. There are almost no
   refund requests, order numbers or legal threats; the risk-keyword rule fired on 2 of 2,224 test comments. Results
   on real tickets will differ.
2. **About 19% auto-handled.** The value is in pre-sorting, the review reasons and the draft, not in replacing agents.
3. **Label quality.** About a third of sampled errors are label noise, and GENERAL is vague. This caps
   achievable accuracy.
4. **One seed per run**, and differences below about 1 point are not established.
5. **STORAGE** is not learned (F1 0.04 after tuning).
6. **Reply faithfulness is low.** Only 10 of 20 drafts are fully supported (§4.4). The sample is small, there was one
   annotator, and the guardrail checks citations, not claims. Drafts need agent review, and an automatic claim check
   is future work.
7. **Names and street addresses are not masked.**
8. **The test set was touched once** during prompt development (§4.4).
9. **Cut for time:** ONNX/int8, the monitoring script, the LLM-classifier comparison, LLM-as-judge, CI, extra seeds.

**What real use would need.** Real tickets and a labelling guideline. Integration with the ticketing system.
Sign-in and role-based access. An SLA and on-call. A shadow-mode rollout before the auto-handling path goes live.
Legal review of PII handling under Vietnam's personal-data protection rules.

---

## Appendix: reproduce
See [README.md](../README.md), "Reproduce from scratch". Each run folder holds the `config.yaml`, `env.json`
(library versions, hardware, git commit) and the metrics cited here.
