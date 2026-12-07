# Deliverable 3, version 3: what the professor wants, what we did, what is left

Written 7 December 2026 for the whole team, and for any AI assistant helping a team member. It is meant to be
read from top to bottom once and then used as a checklist. Everything in it was checked against the code and the
archived results on that date.

**How to use this file (for an AI assistant):** read it fully before changing anything. Section 1 is what the
professor asked for in his own words; section 3 is what exists; section 5 is the work, split into tasks with
"done when" criteria. Section 8 lists the rules of the repository (logging, branches, privacy) that must be
followed. Do not start training on a laptop: training runs on Google Colab (section 6).

Contents
1. What the professor asked for (his notes, translated and explained)
2. The project in one page
3. What we built and what the results are
4. Every point of the professor's guide: done or not
5. The work that is left, task by task
6. The Colab run (version 3)
7. The presentation
8. Rules of the repository
9. Reference: numbers, files and commands

---

## 1. What the professor asked for

### 1.1 The general requirement (lab schedule and lab notes)
Deliverable 3 (Lab 11) is *a dataset of generations, and a neural-network or reinforcement-learning experiment on
it*. The lab notes add: find a convenient encoding; maybe answer all five questions in a single pass; one network
or separate ones?; report performance; try answering without running the automaton. The question/answer sets
used for training must be handed in.

The five questions of the project (for every automaton, from a start grid):
1. **State after N:** what does the grid look like after N steps?
2. **Count after N:** how many cells of type X are there after N steps?
3. **Stable:** does the grid stop changing, and from which step?
4. **Cycle:** does it repeat, from which step, with which period?
5. **Occurs:** does a given configuration C ever appear?

### 1.2 The professor's handwritten guide for Deliverable 3
He gave us a page of notes ("Livrabil 3"). Here it is line by line: the original Romanian, the translation, and
what he means.

| # | Original | Translation | What he means |
|---|---|---|---|
| 1 | *creat set date cu sist nostru* | dataset created with our system | The data must come from our own simulator, not from the internet. |
| 2 | *antrenat model răsp întrebări temă* | trained a model that answers the project's questions | The network must answer our five questions, not some other task. |
| 3 | *antrenat în python, pytorch* | trained in Python, PyTorch | The tool he expects. |
| 4 | *constr set date + răspunsuri, input + output* | build the dataset with the answers: input + output | Every example is a pair: the input (grid, rule, N, configuration C) and the correct output (the answer). |
| 5 | *training – validation – testing* | three splits | Train on one part, choose settings on the second, report on the third. |
| 6 | *check for overfitting* | | Show that the model does not just memorise: training loss keeps falling while validation stops improving is the sign. Curves of both are the proof. |
| 7 | *ajustări hiperparametri pe validare, nu ajusta pe test* | tune the hyperparameters on validation, do not tune on test | Every choice (size, dropout, learning rate, epochs, thresholds) is made by looking at validation only. The test set is looked at once, at the end. |
| 8 | *nu trișa acuratețea – ex 100% zero* | don't cheat accuracy, e.g. "100% zero" | If most cells are 0, a model that always says 0 has a high accuracy and learned nothing. Accuracy alone can lie. |
| 9 | *compară performanța cu tot felul de răsp banale: 100% da, 100% nu etc. – trebuie bătute răsp banale* | compare with all kinds of trivial answers: always yes, always no, etc. – the trivial answers must be beaten | Every result must be shown next to trivial answers, and must be better than them. |
| 10 | *câte iterații? ∈ (0, ∞) – acuratețea nu funcționează aici – mean squared error / absolute error* | "how many steps?" is a number from 0 to infinity: accuracy does not work here; use mean squared error / absolute error | For the number answers (stable from which step, cycle start, cycle length, counts) report an error size: MSE and/or MAE. |
| 11 | *cazul binar – acuratețe; importanță diferită false pos / false neg; recall, acuratețe, precizie de raportat* | the binary case: accuracy; false positives and false negatives matter differently; report recall, accuracy, precision | For yes/no answers (stable? occurs?) accuracy is not enough. Report precision (of the "yes" answers, how many were right) and recall (of the true "yes" cases, how many were found), and think about which mistake is worse. |
| 12 | *metrica importantă: scor F1 – medie armonică precizie, recall; macro F1 – F1 pe fiecare clasă + făcut media; F1 să bată baseline-urile triviale* | the important metric is F1, the harmonic mean of precision and recall; macro F1 is F1 for every class, then averaged; F1 must beat the trivial baselines | F1 for the yes/no answers, macro F1 when there are several classes (also "yes" and "no" as two classes, or the cell states of a grid). F1 must beat always-yes / always-no. |
| 13 | *raport cu date + rulat; + progres performanță în timp; mărime set date; cât a durat generat per automat* | a report with the data and the runs; plus how performance progressed over time; the dataset size; how long the generation took per automaton | The written report must contain: the data, the runs, the training curves (performance per epoch), the size of every dataset, and how long generating each automaton's dataset took. |

Two points deserve emphasis because they are where marks are usually lost:
- **Point 7** is a rule, not a suggestion. Our v2 settings were chosen after looking at test numbers. Section 5
  fixes this with a validation-only search and a single final test evaluation.
- **Points 8, 9 and 12**: every metric must be shown next to the trivial answers, including for the yes/no
  questions, where we had not done it yet.

---

## 2. The project in one page

CelLab describes cellular automata in JSON files (`automata/*.json`), runs them with a general engine
(`src/cellab/`), and answers the five questions exactly (by running until the grid repeats). Deliverables:
D1 planning (done), D2 modelling (done, presented), **D3 dataset + neural-network experiment (this file)**,
D4 natural-language parsing (later), final presentation with a GUI at Lab 14.

All 15 automata of the brief exist: 10 update every cell at once (forest fire, epidemic, Brian's Brain, cyclic,
crystal growth, sandpile, diffusion, traffic, voter, forest fire with regrowth); 5 use the "agents" mode for
things that move (Langton's ant, falling sand, Schelling, predator–prey, ecosystem). Game of Life and the 256
elementary rules are extras.

**The research question of D3** (announced in D1): *when can a neural network replace the simulation, and when
can it not?* The hypothesis: a network can learn the rules exactly, but skipping the simulation only works for
simple automata, not chaotic ones (Wolfram classes 3 and 4).

---

## 3. What we built and what the results are

### 3.1 The datasets (point 1, 4 of the guide)
- `cellab dataset datasets/<name>.json` runs thousands of simulations with the ordinary engine and stores, per
  run: the start grid, the grid and the count of every state after each N, the cycle start and length, the step
  from which it is stable, and two "does C occur?" queries (one taken from the run, one with 1–2 cells changed).
  `-1` means "not settled". Code: `src/cellab/dataset.py`.
- Every sample has its own seed (`dataset seed × 1,000,003 + sample number`), so the data is identical every
  time it is generated.
- **18 datasets, 94,380 runs, 27 MB**, in `data/` (`.npz` arrays + `.json` description), listed with statistics in
  [docs/DATASETS.md](../../DATASETS.md):
  - `elementary_w16`: all 256 elementary rules × 200 runs on a ring of 16 cells (51,200 runs), N = 1, 2, 4, …, 64.
    Every run is followed until its cycle is found (up to 70,000 steps), so all five answers are exact.
  - `elementary_w32_test`: the same rules on 32 cells, to test other sizes.
  - one dataset per other automaton (16 × 16 grids, 1,000–3,000 runs each; N up to 32).
- **Questions and answers in words** (to be handed in): `cellab qa data/<name>.npz`;
  `data/elementary_w16_qa.jsonl.gz` holds 1,280,000 pairs; `data/qa_sample.jsonl` is a readable sample.
- `tests/test_dataset.py` checks that every label equals the answer of an ordinary `cellab run`.

### 3.2 The splits (point 5)
In `ml/data.py`: per setting, sample number mod 10 = 8 → validation, = 9 → test, otherwise training
(80 / 10 / 10). For the elementary rules there is a fourth split, **unseen**: 15% of the 88 rule families of every
Wolfram class are never used in training or validation (fixed seed; Rule 30's family is among them). Unseen and
test are both *test* sets: neither may be used to choose anything.

### 3.3 The two networks (points 2, 3)
Both in `ml/models.py`, PyTorch, work in 1D and 2D and on any grid size.

**StepNet: learns one step** (10,434 parameters for the elementary rules)
- Input: the grid (one 0/1 channel per state) and, for elementary rules, the rule's 8 table bits.
- A 3-wide convolution (each cell sees itself and its neighbours: the same idea as the engine's shifted views),
  then three 1×1 layers that decide each cell's next value.
- Applied N times to answer "after N"; run until a grid repeats to answer stable / cycle / occurs
  (`ml/simulate.py`). If the step is exact, all five answers are exact.
- Loss: cross-entropy per cell. Trained on the pairs (step 0 → 1) and (step 1 → 2) of every sample.

**AnswerNet: answers all five questions in one pass** (437,865 parameters, width 96)
- Input: start grid, configuration C, rule bits (elementary), and log(1 + N).
- 8 residual blocks with dilated convolutions (dilations 1, 2, 4, 8, 1, 2, 4, 8) so far-away cells influence
  each other in few layers; the rule and N adjust every block (scale and shift, "FiLM"); dropout 0.15.
- Five heads: grid after N (per cell), count (share of each state), stable (yes/no + from which step),
  cycle (start and length, on a log scale), occurs (yes/no).
- Losses: cross-entropy (grid), absolute error (counts), binary cross-entropy (yes/no), absolute error of
  log(1 + steps) (step numbers). They are combined with learned weights (Kendall et al.), clamped so no task
  can switch itself off.

**Training** (`ml/train.py`): AdamW (learning rate 2e-3, weight decay 5e-4), batch 512, warm-up then cosine
learning-rate decay, mixed precision (bf16) on the GPU, circular-shift augmentation, 80 epochs on Colab (v2).
After every epoch the validation loss is computed and the best epoch is kept (`best.pt`); `history.json` holds
the training and validation loss of every epoch; `--resume` continues after a disconnect.

**Comparisons:** trivial baselines (copy the start grid; most common answer), a gradient-boosting model
(`ml/baselines.py`, scikit-learn `HistGradientBoosting` on grid features + rule bits), one shared AnswerNet
against five single-question networks, three seeds each.

### 3.4 The v2 Colab run
Run by Matei on 23 November on an L4 GPU: 51 models in about 51 minutes, automatic verification
`PASS: 63 | WARN: 4 | FAIL: 0` ([results/verification_report.md](results/verification_report.md)). The metrics and
charts are archived in [results/](results/) (`metrics.json`, `accuracy_by_horizon.png`, `summary.csv`). **The
trained network files (`best.pt`) are only on Matei's Google Drive** (folder `cellab_results_v2`); they are not in
the repository (the root `results/` folder is git-ignored).

### 3.5 The results

**StepNet on the 256 elementary rules**

| Tested on | Runs | Cells right at N = 64 | Whole grids right | Copy-the-start baseline |
|---|---:|---:|---:|---:|
| Seen rules, unseen runs | 4,360 | **100.0%** | **100.0%** | 66.6% |
| Unseen rule families (incl. Rule 30) | 7,600 | **100.0%** | **100.0%** | 65.7% |
| Seen rules, 32 cells | 654 | **100.0%** | **100.0%** | 66.4% |
| Unseen families, 32 cells | 1,140 | **100.0%** | **100.0%** | 64.8% |

**StepNet + simulation** (`ml/simulate.py`): **100% exact on all five answers**, seen and unseen, 16 and 32 cells,
every Wolfram class, including chaotic cycles of 6,016 steps.

**AnswerNet on the elementary rules** (seed 0), cells right after 64 steps:

| Class | Seen rules | Unseen rules |
|---|---:|---:|
| 1 uniform | 99.7% | 97.8% |
| 2 periodic | 90.2% | 83.3% |
| 3 chaotic | 81.0% | 56.6% |
| 4 complex | 56.9% | 59.3% |
| All | 88.8% | 77.3% (copy baseline 65.7%) |

Other answers (all classes): stable F1 0.993 seen / 0.600 unseen; occurs F1 0.855 / 0.741; cycle length mean
absolute error 42.4 seen (median guess 43.8) and 494 unseen (median guess 499): **no skill on cycle lengths**,
which are dominated by chaotic rules. By class, cycle length is nearly exact for class 1 and better than the
median for class 2, with no skill for classes 3–4. This is the D1 hypothesis confirmed.

**Trivial yes/no answers** (computed on 7 December, not yet in the archived reports):

| Question (split) | Share "yes" | Always "no" accuracy | Always "yes" F1 | AnswerNet accuracy / F1 | Gradient boosting F1 |
|---|---:|---:|---:|---:|---:|
| Stable? (test) | 33% | 0.667 | 0.499 | **0.996 / 0.993** | 0.958 |
| Stable? (unseen) | 23% | 0.768 | 0.376 | **0.865 / 0.600** | 0.365 (loses) |
| Occurs? (test) | 52% | 0.479 | 0.685 | **0.838 / 0.855** | 0.751 |
| Occurs? (unseen) | 53% | 0.475 | 0.689 | **0.733 / 0.741** | 0.661 (loses) |

Macro F1 of the trivial answers is only 0.19–0.43. AnswerNet beats every trivial answer; gradient boosting loses
to "always yes" on both unseen questions.

**One network or five** (3 seeds, mean ± std): five separate networks are better on the grid (+5.5 points seen,
+2.2 unseen) and on counts for seen rules; the shared one is better on seen "occurs" by 1.2 points; everything
else is within noise.

**Other automata:** StepNet is 100% exact at N = 32 on 8 of the 10 deterministic automata with whole-number states
(Brian's Brain, crystal growth, cyclic, epidemic, forest fire, Game of Life, traffic, voter); falling sand 97.9%
after 1 step, sandpile 88.5% at N = 32; diffusion (decimal values) within 1% per step. AnswerNet exists for all 16
non-elementary datasets; for Brian's Brain, Game of Life and predator–prey it is no better than the baseline at
N = 32 (the 4 WARNs of the verification). Full table: section 4 of [README.md](README.md).

**Speed** (benchmarks in [README.md](README.md) section 5): AnswerNet answers all five questions in about 3–5 ms
for one grid on a CPU and 53,000 grids/s batched on an L4; StepNet is slower than the simulator for a single grid
but exact.

### 3.6 Things built after the v2 run (7 December)
- **GUI** (`gui/app.py`, `gui/compare.py`, `tests/test_gui.py`, `requirements-gui.txt`, `.streamlit/config.toml`;
  start with `streamlit run gui/app.py`). One test is answered by the simulator, StepNet and AnswerNet side by
  side, with pictures, the five answers, the time each took, and every difference from the simulator highlighted.
  Dark theme, palette #131b23 / #e9f1f7 / #816c61 / #e7dfc6 / #2274a5. It lists every deterministic automaton
  without layers that has a `best.pt` in `results/`. On the laptop only the elementary networks and a weak
  Brian's Brain StepNet exist, so it shows two automata until the Colab networks are copied in (task 10).
- 309 tests pass (299 + 10 for the GUI), on Windows and (299 of them) on Linux.

---

## 4. Every point of the guide: done or not

| # | Point | State | What is missing |
|---|---|---|---|
| 1 | Dataset from our system | **Done** | Generation time (point 13). |
| 2 | Model answering the questions | **Done** | — |
| 3 | Python / PyTorch | **Done** | — |
| 4 | Dataset + answers (input + output) | **Done** | Q/A files for the other 17 datasets (one command each). |
| 5 | Train / validation / test | **Done** (+ unseen split) | — |
| 6 | Check for overfitting | **Partly** | `history.json` exists per model, but no curves are drawn and only one history is in the repo. Task 2. |
| 7 | Tune on validation, not test | **Not satisfied** | v2 settings were chosen after looking at test numbers. Task 4 (search on validation, test once). |
| 8 | Don't cheat accuracy | **Done** | Copy and most-common baselines; results per Wolfram class. Macro F1 over cell states would make it airtight (task 1). |
| 9 | Beat trivial answers (always yes/no) | **Partly** | Computed by hand (table in 3.5) but not in the reports. Task 1. |
| 10 | MSE / MAE for step counts | **Partly** | MAE is reported, MSE/RMSE not. Task 1. |
| 11 | Precision, recall, accuracy; FP vs FN | **Partly** | Precision and recall are computed internally but not written out; no confusion matrix; no statement of which error is worse; the yes/no threshold is fixed at 0.5. Tasks 1 and 3. |
| 12 | F1, macro F1, beat trivial | **Partly** | F1 of "yes" is reported; macro F1 is not. Task 1. |
| 13 | Report: data, runs, progress over time, dataset size, generation time | **Partly** | Report and sizes exist; training curves and generation time missing. Tasks 2 and 5. |

---

## 5. The work that is left

Part A is code (laptop, no GPU). Part B is one Colab run. Part C is the hand-in. Tasks are ordered by value.
Each task says what to do, why, and when it is done.

### The ground rule for all of part B
Every choice is made on **validation** only. The **test and unseen** splits are evaluated **once**, at the end, with
the final models, and that is written in the report. The selection criterion is fixed before the search starts
(task 4) and is not changed after seeing results.

### Part A: code changes

**Task 1. Complete the metrics** (guide points 8–12) – `ml/evaluate.py`, `ml/simulate.py` (uses the same scoring),
`ml/baselines.py`, `ml/verify.py` (summary columns)
- `yes_no_scores`: add precision, recall, the confusion counts (TP, FP, FN, TN), F1 of "no", and macro F1 (mean of
  the F1 of "yes" and of "no"). Keep the existing "F1 = 1.0 when there is no yes and none is said" convention and
  document it.
- Baselines for yes/no questions, with the same metrics: always yes, always no, and the training split's majority
  answer.
- `grid_scores`: add macro F1 over cell states (F1 of each state, averaged), for the model and for the copy and
  most-common baselines. This is the metric that cannot be cheated by "always 0".
- `number_scores`: add RMSE (and MSE) next to MAE, also for the median-guess baseline. Note in the report that RMSE
  is dominated by a few huge chaotic cycles (4,144 and 6,016 steps on 16 cells), which is why MAE and the error on a
  log scale are also given.
- Add the new columns to `summary.csv` and to the verification report.
- Tests in `tests/test_ml.py`: hand-made predictions with known precision/recall/F1/macro F1; always-yes gives
  recall 1; macro F1 of a constant answer is at most 0.5.
- *Done when* `metrics.json` of every model contains these numbers and the baselines, and tests pass.

**Task 2. Training curves** (guide points 6, 13)
- During validation in `ml/train.py`, also record a few validation *metrics* per epoch (cells right at the
  validation horizon, F1 of stable and occurs), not only losses, into `history.json`.
- A small `ml/curves.py` (or a function in `ml/evaluate.py`) that draws, per model, training vs validation loss per
  epoch (and per task for AnswerNet), with the chosen best epoch marked, and validation metrics per epoch. Output
  `curves.png` next to `metrics.json`.
- Archive `history.json` and `curves.png` of every model in `docs/deliverables/D3-dataset/results/<model>/`.
- *Done when* every archived model has a curve, and the report says in one sentence per model family whether
  validation loss flattened or rose while training loss fell (overfitting) and which epoch was kept.

**Task 3. Yes/no threshold chosen on validation** (guide point 11)
- Today "yes" means score > 0. In `ml/evaluate.py`, for stable and occurs, find the threshold that maximises F1 on
  the **validation** split, store it in `metrics.json`, and report test/unseen with both the default and the tuned
  threshold.
- In the report, one paragraph on which mistake is worse. Suggested reasoning: a false "it becomes stable" makes a
  user stop a simulation too early (costly), so precision of "stable = yes" matters more; for "C occurs", a false
  "no" hides a configuration the user was looking for, so recall matters more. If a different weighting is chosen,
  choose it before looking at test.
- *Done when* thresholds come from validation only and both versions are in the report.

**Task 4. Hyperparameter search on validation** (guide point 7) – new `ml/sweep.py`
- Input: a dataset, a list of settings, seeds. For each setting: train, keep the best epoch by validation, compute
  validation metrics, append a row to `sweep.csv`. It must never load the test or unseen splits.
- Selection criterion, fixed in advance: the validation score already used for choosing the best epoch (sum of the
  task losses) for AnswerNet; tie-break by validation cells right at the largest N. Write it at the top of
  `sweep.csv`/the report.
- Settings to search for `answers_elementary` (about 24): width 96 / 192 / 384; dropout 0 / 0.15 / 0.3; learning rate
  1e-3 / 2e-3; epochs 80 / 200. One seed each; then the best 3 settings with 3 seeds; the winner is the best mean.
- Afterwards: train the final models with the winning setting and evaluate test and unseen **once**.
- *Done when* `sweep.csv` exists, the winner is justified by validation numbers only, and the report says so.

**Task 5. Generation time per automaton** (guide point 13) – `src/cellab/dataset.py`, `tools/describe_datasets.py`
- `build_dataset` records the wall-clock time, the number of worker processes and the CPU name in the dataset's
  `.json` (`"seconds"`, `"workers"`, `"machine"`), plus seconds per sample.
- `describe_datasets.py` adds columns "time to generate" and "per run" to `docs/DATASETS.md`.
- Regenerate all 18 datasets on one machine with the same number of workers (a laptop is fine: this is CPU work;
  Colab CPUs are slower). The arrays must come out identical (same seeds): check with a hash or `np.array_equal`
  before replacing the files, then commit the `.json` files.
- *Done when* `docs/DATASETS.md` has a time column for all 18 datasets and the data is unchanged.

**Task 6. Data-size experiment** (guide point 13 "dataset size"; also answers "do we have enough data?")
- Use the existing `--limit` option of `ml/train.py`: train the winning AnswerNet on 5%, 10%, 25%, 50% and 100%
  of the training split (same validation set), plot validation and (at the end, once) test metrics against the
  number of training samples.
- If the curve is still rising at 100%, note it: more data would help, and generating more is cheap.

**Task 7. Capacity experiment** ("is the chaos limit about the network or the automaton?")
- Train the winning AnswerNet at 1×, about 3× and about 10× the parameters (width, and optionally more blocks),
  longer if validation still improves. Report cells right at N = 64 **per Wolfram class**, seen and unseen.
- Expected: classes 1–2 improve a little; class 3 stays near the copy baseline on unseen rules. If so, that is strong
  evidence that the limit is the automaton (no shortcut exists for chaotic rules), not our model. If class 3 does
  improve, that is a result too; report it honestly.

**Task 8. StepNet for falling sand and sandpile**
- Falling sand: cells act one after another in a fixed order, so one step can move sand further than one neighbour
  in a chain. Give StepNet a wider view: an option for two stacked 3-wide convolutions (sees 2 cells away) or a
  5-wide one. Sandpile: 61 grain levels and rare late topplings; train longer and check whether more transitions
  per sample help (the datasets store only steps 0, 1, 2, 4, …; consecutive pairs exist only for 0→1 and 1→2;
  regenerating with more consecutive steps is an option).
- *Done when* both are retrained and reported; 100% is the goal, not a requirement.

**Task 9. Better AnswerNet answers without changing the conclusion**
- Ensemble: average the outputs of the 3 seeds of the final setting (an option `--ensemble` in `ml/evaluate.py`).
  Usually +1–3 points everywhere.
- "Best combination" table: the shared network for the whole-run questions, the single-question network for the
  grid (it won by 5.5 points), and StepNet + simulation where exactness is needed. Report it as a separate line,
  not instead of the plain results.

**Task 10. Put the final networks in the repository and in the GUI**
- Copy the `best.pt` (not `last.pt`, which also holds the optimiser) of the final models into `models/<model>/`
  (about 1.7 MB per AnswerNet, 40 KB per StepNet; about 30 MB in total). Add a `models/README.md` listing what each
  one is and which run produced it.
- `gui/compare.py` `find_models` should look in `models/` first, then `results/`.
- *Done when* a fresh clone can run `streamlit run gui/app.py` and see about 10 automata.

**Task 11 (bonus). One "universal" network for the Life-like rules**
- What: Life-like rules are 2D automata with 2 states and 8 neighbours, defined by "born with k neighbours" and
  "survives with k neighbours" (k = 0..8): 18 bits, 262,144 rules. Game of Life is one of them (B3/S23). One StepNet
  that takes the 18 bits as input, trained on a few thousand rules and tested on rules it never saw (Game of Life
  among them), is the 2D version of our elementary result. It covers only Game of Life among our automata; the 15
  automata of the brief keep their own networks.
- Automaton file `automata/life_like.json`: integer states 0..1, Moore neighbourhood, wrap edges, parameter
  `rule`, one rule with `"then": "(rule >> (count(1) + 9 * self)) & 1"` (bits 0–8: born, bits 9–17: survive).
  Check that `count(1)` works for integer states; otherwise use named states and `count(ALIVE)` with
  `self == ALIVE`. Rule numbers: Game of Life 6152, HighLife (B36/S23) 6216, Seeds (B2/S) 4,
  Day & Night (B3678/S34678) 242120. Test that Game of Life from this file gives exactly the same runs as
  `automata/game_of_life.json`.
- Dataset file `datasets/life_like_16.json`: `settings.rule` as an explicit list of about 3,000 rule numbers (drawn
  with a fixed seed by a small script in `tools/`, plus the named rules above), 20 runs each on 16 × 16, horizons
  1–32, `max_steps` 1,000 as for Game of Life. The existing generator handles this unchanged. About an hour of CPU.
  Decide (before training) whether to leave out rules with B0 (born with 0 neighbours: the whole grid flashes).
- `ml/data.py`: when the dataset is life-like, the condition vector is the 18 bits (now: 8 bits for elementary
  rules only); a fixed 15% of the rules, plus Game of Life, HighLife, Seeds and Day & Night, form the "unseen" split.
- Train StepNet (and optionally AnswerNet) on Colab; evaluate on test and unseen; add a line to the GUI list.
- Expected: StepNet exact on unseen rules (the step is still "look at 8 neighbours"); AnswerNet good on calm rules,
  weak on chaotic ones.

**Task 12. Question/answer files for the other datasets** (hand-in, guide point 4)
- `cellab qa data/<name>.npz` for each of the 17 other datasets (about a minute each), if the hand-in should
  include them (recommended: it is what "the question/answer sets used for training" means).

### Part B: the Colab run → section 6
### Part C: hand-in → section 7

---

## 6. The Colab run (version 3)

A new notebook `notebooks/D3_v3_experiments.ipynb` (keep the v2 notebook as it is), saving to the Drive folder
`cellab_results_v3`, with resume after a disconnect, in this order:

| Part | What | Estimated time on an L4 |
|---|---|---|
| 1 | Setup: clone `main`, install, mount Drive, check that the data files are present | minutes |
| 2 | Search on validation for `answers_elementary` (task 4) | 1.5–2 h |
| 3 | Final elementary models with the winning setting, 3 seeds; five single-question networks with the same setting | 30–45 min |
| 4 | Capacity experiment (task 7) | 1–2 h |
| 5 | Data-size experiment (task 6) | 30–60 min |
| 6 | AnswerNet for the other 16 automata with the winning setting (3 seeds if time allows) | 30–60 min |
| 7 | StepNet for falling sand and sandpile (task 8); re-evaluate the other StepNets with the new metrics | 20–30 min |
| 8 | Life-like universal network (task 11), if done | 30–60 min |
| 9 | Final evaluation on test and unseen, **once**: all metrics, thresholds from validation, ensembles, StepNet + simulation, gradient boosting, curves, summary tables, verification report | 15–30 min |

Total about 5–7 hours; parts can run in separate sessions. The evaluation code and the selection criterion are
written before part 2 starts and are not changed after looking at results. After the run: download
`cellab_results_v3`, archive `metrics.json`, `history.json`, `curves.png`, `accuracy_by_horizon.png`,
`sweep.csv`, `summary.csv` and the verification report into `docs/deliverables/D3-dataset/results/` (v2 results are
kept, e.g. in a `v2/` subfolder, so earlier numbers stay traceable), copy the final `best.pt` files into `models/`
(task 10), and update [README.md](README.md) and [STATUS.md](STATUS.md) with the new numbers.

**What to look for in the results**
- The search: is the winner clearly better than the v2 setting on validation, or within noise? Either is fine.
- Curves: validation loss flattening or rising while training loss falls = overfitting; the best epoch should be
  near where validation stops improving.
- Every metric next to the trivial answers. Anything that does not beat them is reported as such.
- Per class: classes 1–2 good, class 3 weak on unseen rules even for the largest network (the main conclusion).
- StepNet + simulation still 100% exact (it should not change).

---

## 7. The presentation (Lab 11)

Same style as the D2 deck: plain, descriptive slide titles (no slogans), real numbers only, one idea per slide.
Suggested slides:
1. What was asked (dataset + NN experiment) and the question we answer: when can a network replace the simulation?
2. The dataset: made by our engine, exact labels, sizes, generation times, splits incl. unseen rule families.
3. Input and output: the encoding; the five questions as five heads.
4. The two networks: StepNet (one step = a 3-wide convolution, the same idea as the engine's shifted views) and
   AnswerNet (one pass).
5. How we trained and chose settings: AdamW, schedule, best epoch on validation, search on validation, test once.
6. Overfitting check: training vs validation curves.
7. StepNet: 100% exact, also on unseen rules and wider grids; StepNet + simulation exact on all five answers.
8. AnswerNet per Wolfram class and N: good on classes 1–2, fails on chaotic rules; capacity experiment.
9. Yes/no questions: precision, recall, F1, macro F1, next to always-yes / always-no; which mistake is worse.
10. Number questions: MAE / RMSE next to the median guess.
11. One network or five; gradient boosting; data-size curve.
12. 2D automata and the Life-like universal network (if done).
13. Conclusion: networks learn the rules exactly; skipping the simulation fails where the automaton is chaotic.
14. Live demo with the GUI: Rule 30 (StepNet exact, AnswerNet wrong, timings) and a class-1 rule (both right).

---

## 8. Rules of the repository

- **AI conversations must be saved** (course rule). Claude Code sessions in the project folder are saved
  automatically by a hook into `docs/ai-logs/raw/` and `docs/ai-logs/readable/` (both git-ignored). Conversations
  with other assistants: export into `docs/ai-logs/raw/` as `YYYY-MM-DD_<assistant>_<topic>.md`.
- **Published logs must not contain personal information** (names, e-mail addresses, account names, private
  projects, university, city). They are published with `python tools/publish_ai_logs.py`, which needs a local
  redaction list (`docs/ai-logs/redact.txt`, never committed). Only publish logs after reading the result.
- **Branches:** the GitHub branch is `main`. On one team laptop there is a local branch named `main` that contains
  unredacted logs: it must never be pushed; that laptop works on the branch `agents-mode` and pushes with
  `git push origin agents-mode:main`. Everyone else: pull before starting, work on `main`, push small commits.
- **Commit under your own name**: individual contribution can change the final grade.
- **Do not commit**: `results/` (root, git-ignored), `runs/`, `last.pt` files, secrets, raw logs.
- **Keep the old numbers traceable**: do not overwrite v2 results without keeping a copy.
- **Run the tests before pushing:** `python -m pytest` (309 tests; the ML and GUI ones need
  `pip install -r requirements-gui.txt`).
- **Style of documents and slides**: plain language, plain descriptive titles, no marketing words, real numbers only.

---

## 9. Reference

**Setup**
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-gui.txt   # requirements-gui includes the ML packages
pip install -e .
python -m pytest
```

**Commands**
```bash
cellab dataset datasets/elementary_w16.json --workers 4            # generate a dataset into data/
cellab qa data/elementary_w16.npz --out data/elementary_w16_qa.jsonl.gz
python -m ml.train answers data/elementary_w16.npz --out results/answers_elementary --epochs 80
python -m ml.evaluate answers data/elementary_w16.npz results/answers_elementary/best.pt --out results/answers_elementary
python -m ml.simulate data/elementary_w16.npz results/step_elementary/best.pt --out results/simulated_elementary
python -m ml.verify results/
streamlit run gui/app.py
```

**Files**

| Path | What |
|---|---|
| `src/cellab/` | The engine, file formats, questions, datasets (`dataset.py`), CLI |
| `automata/`, `experiments/` | Automaton and experiment files |
| `datasets/`, `data/` | Dataset descriptions and the generated datasets |
| `ml/data.py` | Loading and splits (train/val/test/unseen) |
| `ml/models.py` | StepNet, AnswerNet |
| `ml/train.py` | Training, losses, loss weighting, resume |
| `ml/evaluate.py` | Metrics and baselines → `metrics.json`, charts |
| `ml/simulate.py` | All five answers by running StepNet until a repeat |
| `ml/baselines.py` | Gradient-boosting comparison |
| `ml/verify.py` | Automatic checks and speed benchmarks over a results folder |
| `ml/eca.py` | Elementary rules: families, Wolfram classes, held-out families |
| `notebooks/D3_train_on_colab.ipynb` | The v2 training notebook |
| `gui/` | The GUI (simulator vs networks side by side) |
| `docs/DATASETS.md` | Dataset table (written by `tools/describe_datasets.py`) |
| `docs/deliverables/D3-dataset/README.md` | The D3 report: design, results, how to reproduce |
| `docs/deliverables/D3-dataset/STATUS.md` | Short checklist (update it when tasks are done) |
| `docs/deliverables/D3-dataset/results/` | Archived metrics and charts of every model |

**Key numbers to remember**
- Data: 18 datasets, 94,380 runs, 27 MB; elementary: 51,200 runs, 4,360 test runs (seen), 7,600 unseen runs.
- StepNet: 10,434 parameters; 100% exact everywhere on elementary rules; 8/10 2D automata exact.
- AnswerNet: 437,865 parameters; 77.3% of cells at N = 64 on unseen rules (copy baseline 65.7%); class 3 unseen 56.6%.
- Trivial baselines: stable "always no" accuracy 0.768 unseen; occurs "always yes" F1 0.689 unseen.
- v2 run: 51 models, about 51 minutes on an L4, PASS 63 / WARN 4 / FAIL 0.
