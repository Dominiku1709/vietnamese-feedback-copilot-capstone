# CLAUDE.md

Vietnamese customer-feedback triage + RAG reply copilot. Course-final project and portfolio piece.
**Read `PRD.md` before doing anything.** It defines scope, phases, exit criteria and open decisions.

## How to work with the owner
- Work **one phase at a time** (PRD §9). Before writing code for a phase, present a short plan:
  files to create/change, interfaces, and any PRD §11 decisions that are still open. **Wait for explicit approval.**
- At the end of a phase, show the exit criteria results and wait for approval before starting the next phase.
- Point out mistakes in the owner's requests or in this repo directly, with a suggested fix.
- If a requirement in the PRD is unclear or conflicts with the code, ask; don't guess silently.

## Hard rules
- **Test split is frozen.** Tune thresholds, hyper-parameters and prompts on `dev` only. Report on `test`.
- **No invented numbers.** Every metric in README, report or slides must come from a file in `runs/`; cite the path.
  Business-cost figures are labelled as assumptions (PRD §1.2).
- **Every experiment** = a YAML in `configs/` + a run folder created with `src/runlog.make_run_dir`. Fixed seed. Change one variable per controlled experiment.
- **GPU training runs on Kaggle**, not here. When training is needed, update `notebooks/kaggle_runner.ipynb` (or give the exact cells), ask the owner to run it, and wait for the `runs/` output to be committed.
- **Secrets** only via environment variables / `.env` (git-ignored) / Kaggle Secrets. Never print or commit keys.
- **Never commit** `data/raw/`, `data/processed/`, model weights, `artifacts/`, `logs/`, or real customer data.
- LLM calls: temperature 0 for classification/judging, cache every response to `runs/.../responses.jsonl`, mask PII first.
- The policy corpus is for a **fictional** shop; never use a real retailer's name or branding.

## Commands
```bash
pip install -r requirements.txt                    # + torch (CPU) for local PhoBERT inference
bash scripts/download_data.sh                      # UIT-ViSFD -> data/raw/
python -m src.data report                          # runs/data_report.json
python -m src.data segment --segmenter underthesea # or vncorenlp (needs Java)
python -m src.baseline --config configs/baseline.yaml
python -m src.train --config configs/phobert_seg.yaml --limit 64   # smoke test only (override Kaggle paths in config first, PRD §13.4); real runs on Kaggle
python -m src.compare                              # runs/summary.md
python -m src.explain --run runs/<run> --model <model dir | model.joblib>
```

## Code conventions
- Python ≥ 3.10, type hints, modules run as `python -m src.<module>`.
- Text: Unicode NFC, keep case (PhoBERT is cased). Label order is `src.data.LABELS` (10 aspects + `NEG`).
- Metrics go through `src/evaluate.py` so every model is scored the same way.
- Add unit tests under `tests/` for parsing, routing, HITL rules, PII masking and API schemas.
