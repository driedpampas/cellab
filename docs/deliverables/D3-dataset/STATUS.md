# Deliverable 3: what is done and what is left

Updated 8 December 2026 after the final **v4** Colab L4 run (`39.1 min`, 62 audited models, `PASS: 74 | WARN: 4 | FAIL: 0`). Full methodology, tables, and analysis are in [README.md](README.md); the professor's 13-point guide and task breakdown are in [HANDOFF_V3.md](HANDOFF_V3.md).

## Summary

| Part | State |
|---|---|
| All 15 automata from the brief + Game of Life + 256 elementary rules | Done |
| 18 datasets (94,380 runs, 27 MB) + generation times per automaton | Done, bit-exact verified (`17.1 min` on 4 workers), documented in [docs/DATASETS.md](../../DATASETS.md) |
| Question/answer set (`elementary_w16_qa.jsonl.gz` + `qa_sample.jsonl`) | Done (`1,280,000` pairs); optional 1-command `cellab qa` for remaining 17 datasets |
| Complete metrics (precision, recall, F1, macro F1, MAE, MSE/RMSE) + trivial baselines | **Done** (Task 1) |
| Training & overfitting curves (`history.json` + `curves.png` for all 62 models) | **Done** (Task 2) |
| Validation-tuned yes/no thresholds + FP vs. FN analysis | **Done** (Task 3) |
| Validation-only 24-config hyperparameter sweep + top-3 × 3-seed confirmation | **Done** (Task 4; `sweep.csv`, `sweep_summary.json`) |
| Data-size scaling curve (`5%, 10%, 25%, 50%, 100%`) | **Done** (Task 6; `data_size_curve.png`, `datasize_results.csv`) |
| Capacity scaling (`width 96 / 192 / 384`, 12× params) per Wolfram class | **Done** (Task 7; `capacity_by_class.png`, `capacity_results.csv`) — unseen Class 3 chaos stays flat (`56.3% → 57.4%`) |
| Wider 2-layer `StepNet` for `falling_sand_16` & `sandpile_16` | **Done** (Task 8; `falling_sand_16` 1-step `97.8% → 99.1%` PASS, 32-step `75.1% → 80.7%`) |
| 3-seed ensemble + "Best Combination" table | **Done** (Task 9; unseen `occurs` F1 `0.769`, `stable` F1 `0.738`, cells `80.5%` / `only_state` `81.7%`) |
| Exact `StepNet` + Brent cycle simulation (`ml/simulate.py`) | **Done — 100.0% exact on all 5 questions**, seen/unseen, 16 & 32 cells |
| Gradient-boosting baseline (`HistGradientBoosting`) | **Done** — `AnswerNet` beats GBDT on unseen count, `stable`, and `occurs` (GBDT loses to always-yes on unseen) |
| Final v4 checkpoints in `models/` + Streamlit GUI (`gui/app.py`) | **Done** (Task 10; 20 checkpoints, 62.8 MB, 10 automata working out of the box) |
| Archived results (v4 in `results/`, v2 preserved in `results/v2/`) | **Done** |
| Automated test suite (`python -m pytest`) | **Done — 313 passed** |
| Lab 11 presentation slides | **Not started** (ready — all numbers, curves, and plots archived; 14-slide outline in [HANDOFF_V3.md](HANDOFF_V3.md#7-the-presentation-lab-11)) |

## History of Colab runs
- **v1 (23 Nov):** 34 models on L4 (30.8 min), `PASS: 47 | WARN: 1 | FAIL: 0`.
- **v2 (23 Nov):** 51 models on L4 (~51 min), `PASS: 63 | WARN: 4 | FAIL: 0`; added 3 seeds, `ml/simulate.py`, GBDT, and decimal `diffusion_16`. Archived in `docs/deliverables/D3-dataset/results/v2/`.
- **v3 (8 Dec):** Full 24-config validation sweep + v3 tasks on L4/A100 (`cellab_results_v3`). Post-run audit caught two bugs in `ml/train.py`: rule-ordered `--limit` slicing (`9196e1a`) and even-index validation parity (`b6ce137`).
- **v4 (8 Dec, final):** Clean rerun of all 28 affected runs on L4 (`39.1 min`, `notebooks/D3_v4_rerun.ipynb`, `cellab_results_v4`), reusing the 28 unaffected v3 runs, with one-shot final evaluation on `test` and `unseen`. **62 audited models, `PASS: 74 | WARN: 4 | FAIL: 0`.**

## Remaining before Lab 11 hand-in
- [ ] Build the 14-slide Lab 11 presentation following the outline in [HANDOFF_V3.md](HANDOFF_V3.md#7-the-presentation-lab-11) using the archived plots in `docs/deliverables/D3-dataset/results/`.
- [ ] Optional (Task 12): run `cellab qa data/<name>.npz` for the remaining 17 datasets if all Q/A `.jsonl.gz` files are needed for hand-in.
- [ ] Optional (Task 11 bonus): universal 18-bit Life-like 2D network (only if extra time allows).
- [ ] Export/publish redacted AI conversation logs (`python tools/publish_ai_logs.py`) after reviewing the redacted output.
