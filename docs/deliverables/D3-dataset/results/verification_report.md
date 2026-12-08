# Verification & Benchmark Report (`cuda`)

- **Models audited:** 62
- **PASS:** 74 | **WARN:** 4 | **FAIL:** 0 | **SKIP:** 0

## Core Hypothesis Checks

| Status | Check | Detail |
|---|---|---|
| PASS | StepNet 16-cell exactness (test, N=64) | cells=1.0000, grids=1.0000 |
| PASS | StepNet 16-cell exactness (unseen, N=64) | cells=1.0000, grids=1.0000 |
| PASS | StepNet 32-cell transfer exactness (test, N=64) | cells=1.0000, grids=1.0000 |
| PASS | StepNet 32-cell transfer exactness (unseen, N=64) | cells=1.0000, grids=1.0000 |
| PASS | AnswerNet beats baselines (test, N=64) | model=0.9057 vs best_baseline=0.6658 (+0.2399) |
| PASS | Wolfram class ordering (test, N=64): Class 1 & 2 > Class 3 | C1=0.998, C2=0.925, C3=0.814 |
| PASS | Chaotic horizon collapse (test): Class 3 drops N=1 -> N=64 | C3 N=1=0.988 -> N=64=0.814 |
| PASS | AnswerNet cycle length, classes 1-2 (test): error under half the median guess | MAE=0.05 vs median 7.02, MAE=1.83 vs median 9.18 |
| PASS | AnswerNet beats baselines (unseen, N=64) | model=0.7943 vs best_baseline=0.6566 (+0.1378) |
| PASS | Wolfram class ordering (unseen, N=64): Class 1 & 2 > Class 3 | C1=0.984, C2=0.867, C3=0.574 |
| PASS | Chaotic horizon collapse (unseen): Class 3 drops N=1 -> N=64 | C3 N=1=0.973 -> N=64=0.574 |
| PASS | AnswerNet cycle length, classes 1-2 (unseen): error under half the median guess | MAE=0.06 vs median 6.94, MAE=2.81 vs median 9.32 |
| PASS | StepNet + simulation: exact whole-run answers (test) | cycle length=1.0000, cycle start=1.0000, stable=1.0000, occurs=1.0000, cells N=64=1.0000 |
| PASS | StepNet + simulation: exact whole-run answers (unseen) | cycle length=1.0000, cycle start=1.0000, stable=1.0000, occurs=1.0000, cells N=64=1.0000 |

## Live Simulator Cross-Checks

| Status | Model | Target | Cells match | Extra |
|---|---|---|---|---|
| PASS | `step_elementary` | live engine rules [0, 30, 90, 110, 184], width=16, N=64 | 1.0000 | grids=1.0000 |
| PASS | `step_elementary` | live engine rules [0, 30, 90, 110, 184], width=32, N=64 | 1.0000 | grids=1.0000 |

## Cycle length by Wolfram class

Error is in steps; log error is |log(1 + said) - log(1 + true)|. The median guess is the training median.

| Method | Split | Class | Runs | Exactly right | Error | Median-guess error | Log error | Median-guess log error |
|---|---|---|---|---|---|---|---|---|
| AnswerNet (one pass) | test | all | 4360 | 0.480 | 37.67 | 43.77 | 0.196 | 1.116 |
| AnswerNet (one pass) | test | 1 uniform | 440 | 0.977 | 0.05 | 7.02 | 0.003 | 1.484 |
| AnswerNet (one pass) | test | 2 periodic | 3320 | 0.437 | 1.83 | 9.18 | 0.114 | 0.986 |
| AnswerNet (one pass) | test | 3 chaotic | 400 | 0.490 | 134.14 | 125.20 | 0.678 | 1.385 |
| AnswerNet (one pass) | test | 4 complex | 200 | 0.080 | 522.32 | 535.91 | 1.013 | 1.928 |
| AnswerNet (one pass) | unseen | all | 7600 | 0.267 | 493.49 | 498.83 | 0.871 | 1.575 |
| AnswerNet (one pass) | unseen | 1 uniform | 400 | 0.943 | 0.06 | 6.94 | 0.023 | 1.482 |
| AnswerNet (one pass) | unseen | 2 periodic | 5200 | 0.281 | 2.81 | 9.32 | 0.238 | 1.0 |
| AnswerNet (one pass) | unseen | 3 chaotic | 1200 | 0.131 | 3070.02 | 3074.53 | 3.717 | 4.187 |
| AnswerNet (one pass) | unseen | 4 complex | 800 | 0.043 | 64.81 | 63.05 | 1.133 | 1.445 |
| Gradient boosting | test | all | 4360 | 0.314 | 37.98 | 43.77 | 0.35 | 1.116 |
| Gradient boosting | test | 1 uniform | 440 | 0.823 | 0.46 | 7.02 | 0.103 | 1.484 |
| Gradient boosting | test | 2 periodic | 3320 | 0.294 | 2.97 | 9.18 | 0.235 | 0.986 |
| Gradient boosting | test | 3 chaotic | 400 | 0.072 | 124.20 | 125.21 | 1.103 | 1.385 |
| Gradient boosting | test | 4 complex | 200 | 0.010 | 529.28 | 535.91 | 1.297 | 1.928 |
| Gradient boosting | unseen | all | 7600 | 0.075 | 497.70 | 498.83 | 1.278 | 1.575 |
| Gradient boosting | unseen | 1 uniform | 400 | 0.417 | 0.81 | 6.95 | 0.3 | 1.482 |
| Gradient boosting | unseen | 2 periodic | 5200 | 0.073 | 8.23 | 9.32 | 0.71 | 1.0 |
| Gradient boosting | unseen | 3 chaotic | 1200 | 0.018 | 3072.74 | 3074.53 | 4.037 | 4.187 |
| Gradient boosting | unseen | 4 complex | 800 | 0.005 | 65.10 | 63.05 | 1.316 | 1.445 |
| StepNet + simulation | test | all | 4360 | 1.000 | 0.00 | 43.77 | 0.0 | 1.116 |
| StepNet + simulation | test | 1 uniform | 440 | 1.000 | 0.00 | 7.02 | 0.0 | 1.484 |
| StepNet + simulation | test | 2 periodic | 3320 | 1.000 | 0.00 | 9.18 | 0.0 | 0.986 |
| StepNet + simulation | test | 3 chaotic | 400 | 1.000 | 0.00 | 125.20 | 0.0 | 1.385 |
| StepNet + simulation | test | 4 complex | 200 | 1.000 | 0.00 | 535.91 | 0.0 | 1.928 |
| StepNet + simulation | unseen | all | 7600 | 1.000 | 0.00 | 498.83 | 0.0 | 1.575 |
| StepNet + simulation | unseen | 1 uniform | 400 | 1.000 | 0.00 | 6.94 | 0.0 | 1.482 |
| StepNet + simulation | unseen | 2 periodic | 5200 | 1.000 | 0.00 | 9.32 | 0.0 | 1.0 |
| StepNet + simulation | unseen | 3 chaotic | 1200 | 1.000 | 0.00 | 3074.53 | 0.0 | 4.187 |
| StepNet + simulation | unseen | 4 complex | 800 | 1.000 | 0.00 | 63.05 | 0.0 | 1.445 |

## Yes/No questions vs trivial baselines

| Method | Split | Question | Acc | Prec | Rec | F1 | Macro F1 | Val-tuned F1 | Always-yes F1 | Best trivial Macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| AnswerNet (one pass) | test | stable | 0.996 | 0.995 | 0.992 | 0.993 | 0.995 | 0.993 | 0.499 | 0.400 |
| AnswerNet (one pass) | test | occurs | 0.856 | 0.876 | 0.843 | 0.860 | 0.856 | 0.876 | 0.685 | 0.342 |
| AnswerNet (one pass) | unseen | stable | 0.896 | 0.982 | 0.560 | 0.713 | 0.825 | 0.721 | 0.376 | 0.434 |
| AnswerNet (one pass) | unseen | occurs | 0.730 | 0.856 | 0.584 | 0.694 | 0.726 | 0.759 | 0.689 | 0.344 |
| AnswerNet (3-seed ensemble) | test | stable | 0.997 | 0.997 | 0.993 | 0.995 | 0.996 | 0.995 | 0.499 | 0.400 |
| AnswerNet (3-seed ensemble) | test | occurs | 0.871 | 0.869 | 0.887 | 0.878 | 0.871 | 0.887 | 0.685 | 0.342 |
| AnswerNet (3-seed ensemble) | unseen | stable | 0.903 | 0.980 | 0.592 | 0.738 | 0.839 | 0.738 | 0.376 | 0.434 |
| AnswerNet (3-seed ensemble) | unseen | occurs | 0.764 | 0.866 | 0.653 | 0.744 | 0.763 | 0.768 | 0.689 | 0.344 |
| Gradient boosting | test | stable | 0.973 | 0.974 | 0.944 | 0.958 | 0.969 | — | 0.499 | 0.400 |
| Gradient boosting | test | occurs | 0.750 | 0.779 | 0.726 | 0.751 | 0.750 | — | 0.685 | 0.342 |
| Gradient boosting | unseen | stable | 0.818 | 0.964 | 0.225 | 0.365 | 0.629 | — | 0.376 | 0.434 |
| Gradient boosting | unseen | occurs | 0.680 | 0.746 | 0.593 | 0.661 | 0.679 | — | 0.689 | 0.344 |
| StepNet + simulation | test | stable | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | 0.499 | 0.400 |
| StepNet + simulation | test | occurs | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | 0.685 | 0.342 |
| StepNet + simulation | unseen | stable | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | 0.376 | 0.434 |
| StepNet + simulation | unseen | occurs | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | 0.689 | 0.344 |

## Shared (5-head) vs Separate (1-head)

Mean ± standard deviation over the seeds trained (count in the last column). "within noise": the difference is smaller than the two standard deviations added.

| Split | Task | Metric | Shared | Single | Delta | Winner | Seeds |
|---|---|---|---|---|---|---|---|
| test | `state` | cells_correct (N=64) | 0.9055 ± 0.0006 | 0.9491 ± 0.0008 | -0.0436 | single | 3 / 3 |
| test | `count` | count_error (N=64) | 0.5520 ± 0.0150 | 0.3624 ± 0.0056 | +0.1896 | single | 3 / 3 |
| test | `stable` | stable F1 | 0.9938 ± 0.0009 | 0.9909 ± 0.0007 | +0.0029 | shared | 3 / 3 |
| test | `cycle` | cycle_length MAE | 37.4929 ± 0.1723 | 32.3972 ± 0.6672 | +5.0957 | single | 3 / 3 |
| test | `occurs` | occurs F1 | 0.8631 ± 0.0059 | 0.8399 ± 0.0120 | +0.0231 | shared | 3 / 3 |
| unseen | `state` | cells_correct (N=64) | 0.7954 ± 0.0017 | 0.8162 ± 0.0022 | -0.0207 | single | 3 / 3 |
| unseen | `count` | count_error (N=64) | 1.1284 ± 0.0199 | 1.2172 ± 0.0364 | -0.0888 | shared | 3 / 3 |
| unseen | `stable` | stable F1 | 0.7444 ± 0.0588 | 0.5689 ± 0.0572 | +0.1755 | shared | 3 / 3 |
| unseen | `cycle` | cycle_length MAE | 498.4667 ± 5.7778 | 511.5285 ± 12.9940 | -13.0617 | within noise | 3 / 3 |
| unseen | `occurs` | occurs F1 | 0.7194 ± 0.0249 | 0.7091 ± 0.0131 | +0.0103 | within noise | 3 / 3 |

## Inference Speed Benchmarks

Not a like-for-like race: the simulator runs one grid at a time on the CPU, the networks run batches on the GPU, and AnswerNet's answers are not exact. Compare rows with the same batch and device.

| Method | Horizon N | Batch | ms / sample | Samples / s |
|---|---|---|---|---|
| cellab simulator (CPU) | 1 | 1 | 0.1090 | 9,173.2 |
| cellab simulator (CPU) | 8 | 1 | 0.8385 | 1,192.6 |
| cellab simulator (CPU) | 64 | 1 | 6.7335 | 148.5 |
| StepNet rollout (cuda) | 1 | 1 | 0.5684 | 1,759.3 |
| StepNet rollout (cuda) | 8 | 1 | 4.1857 | 238.9 |
| StepNet rollout (cuda) | 64 | 1 | 33.2865 | 30.0 |
| StepNet rollout (cuda) | 1 | 256 | 0.0022 | 455,335.3 |
| StepNet rollout (cuda) | 8 | 256 | 0.0169 | 59,013.6 |
| StepNet rollout (cuda) | 64 | 256 | 0.1334 | 7,498.7 |
| AnswerNet 1-pass (cuda) | 64 | 1 | 5.1151 | 195.5 |
| AnswerNet 1-pass (cuda) | 64 | 256 | 0.0220 | 45,528.9 |
| cellab 2D game_of_life_16 (CPU) | 32 | 1 | 9.9339 | 100.7 |
| StepNet 2D game_of_life_16 (cuda) | 32 | 64 | 0.2735 | 3,656.9 |
| AnswerNet 2D game_of_life_16 (cuda) | 32 | 64 | 0.1550 | 6,453.4 |

## Model Audit

| Status | Model | Epochs | Best ep | Time (s) | Cells N=1 | Cells last | vs Base | Notes |
|---|---|---|---|---|---|---|---|---|
| WARN | `answers_brians_brain_16` | 80 | 18 | 375.4 | 0.9974 | 0.9278 | +0.0000 | last-horizon cells 0.928 no better than baseline 0.928 |
| PASS | `answers_crystal_growth_16` | 80 | 75 | 241.1 | 0.9999 | 0.992 | +0.5886 |  |
| PASS | `answers_cyclic_16` | 80 | 15 | 376.2 | 0.9382 | 0.9036 | +0.1246 |  |
| PASS | `answers_diffusion_16` | 80 | 75 | 143.3 | 0.5051 | 0.859 | +0.5483 |  |
| PASS | `answers_ecosystem_16` | 80 | 71 | 158.7 | 0.8341 | 0.6477 | +0.3028 |  |
| PASS | `answers_elementary` | 59 | 24 | 269.7 | 0.9944 | 0.9057 | +0.2399 |  |
| PASS | `answers_elementary_ensemble` | None | [24, 23, 22] | None | 1.0 | 0.913 | +0.2472 |  |
| PASS | `answers_elementary_on_elementary_w32_test` | None | 24 | None | 0.992 | 0.9018 | +0.2379 |  |
| PASS | `answers_elementary_seed1` | 58 | 23 | 177.8 | 0.9995 | 0.906 | +0.2402 |  |
| PASS | `answers_elementary_seed2` | 57 | 22 | 166.2 | 0.9974 | 0.9048 | +0.2390 |  |
| PASS | `answers_epidemic_16` | 80 | 77 | 201.1 | 1.0 | 0.9998 | +0.0067 |  |
| PASS | `answers_falling_sand_16` | 80 | 74 | 153.4 | 0.98 | 0.9754 | +0.2244 |  |
| PASS | `answers_forest_fire_16` | 80 | 41 | 203.5 | 0.9998 | 0.9914 | +0.0368 |  |
| PASS | `answers_forest_fire_regrowth_16` | 80 | 23 | 140.2 | 0.9773 | 0.8215 | +0.1889 |  |
| WARN | `answers_game_of_life_16` | 80 | 34 | 295.8 | 0.9972 | 0.8647 | -0.0000 | last-horizon cells 0.865 no better than baseline 0.865 |
| PASS | `answers_langtons_ant_16` | 80 | 74 | 285.0 | 0.9999 | 0.9674 | +0.0174 |  |
| WARN | `answers_predator_prey_16` | 80 | 30 | 129.8 | 0.6943 | 0.9648 | -0.0023 | last-horizon cells 0.965 no better than baseline 0.967 |
| PASS | `answers_sandpile_16` | 80 | 74 | 181.6 | 0.9986 | 0.785 | +0.1984 |  |
| PASS | `answers_schelling_16` | 80 | 33 | 129.7 | 0.8035 | 0.9648 | +0.3513 |  |
| PASS | `answers_traffic_w16` | 80 | 48 | 46.3 | 0.9996 | 0.9996 | +0.1900 |  |
| PASS | `answers_voter_16` | 80 | 23 | 107.0 | 0.9953 | 0.9878 | +0.3581 |  |
| PASS | `cap_w192_elementary` | 63 | 28 | 155.1 | 0.995 | 0.8927 | +0.2269 |  |
| PASS | `cap_w384_elementary` | 59 | 24 | 269.7 | 0.9944 | 0.9057 | +0.2399 |  |
| PASS | `cap_w96_elementary` | 67 | 32 | 158.0 | 0.9108 | 0.8739 | +0.2081 |  |
| PASS | `datasize_100pct_elementary` | 59 | 24 | 269.7 | 0.9944 | 0.9057 | +0.2399 |  |
| PASS | `datasize_10pct_elementary` | 72 | 37 | 33.4 | 0.6651 | 0.8228 | +0.1570 |  |
| PASS | `datasize_25pct_elementary` | 68 | 33 | 57.6 | 0.797 | 0.8592 | +0.1934 |  |
| PASS | `datasize_50pct_elementary` | 62 | 27 | 73.1 | 0.9538 | 0.878 | +0.2121 |  |
| PASS | `datasize_5pct_elementary` | 97 | 62 | 35.0 | 0.646 | 0.8202 | +0.1544 |  |
| PASS | `gbdt_elementary` | None | None | None | None | None | — |  |
| PASS | `only_count_elementary` | 160 | 147 | 460.9 | 0.1863 | 0.2774 | -0.3884 |  |
| PASS | `only_count_elementary_seed1` | 160 | 156 | 473.7 | 0.2476 | 0.2967 | -0.3691 |  |
| PASS | `only_count_elementary_seed2` | 160 | 155 | 459.0 | 0.3034 | 0.391 | -0.2748 |  |
| PASS | `only_cycle_elementary` | 160 | 126 | 301.5 | 0.4662 | 0.4967 | -0.1691 |  |
| PASS | `only_cycle_elementary_seed1` | 113 | 78 | 323.3 | 0.5082 | 0.4951 | -0.1707 |  |
| PASS | `only_cycle_elementary_seed2` | 120 | 85 | 344.8 | 0.4926 | 0.529 | -0.1368 |  |
| PASS | `only_occurs_elementary` | 50 | 15 | 258.0 | 0.4119 | 0.4071 | -0.2587 |  |
| PASS | `only_occurs_elementary_seed1` | 49 | 14 | 153.8 | 0.4669 | 0.4355 | -0.2303 |  |
| PASS | `only_occurs_elementary_seed2` | 48 | 13 | 142.6 | 0.5016 | 0.4831 | -0.1827 |  |
| PASS | `only_stable_elementary` | 77 | 42 | 223.2 | 0.4133 | 0.5063 | -0.1595 |  |
| PASS | `only_stable_elementary_seed1` | 78 | 43 | 224.6 | 0.4764 | 0.4576 | -0.2082 |  |
| PASS | `only_stable_elementary_seed2` | 52 | 17 | 151.3 | 0.4898 | 0.4625 | -0.2034 |  |
| PASS | `only_state_elementary` | 90 | 55 | 247.4 | 1.0 | 0.9492 | +0.2834 |  |
| PASS | `only_state_elementary_seed1` | 82 | 47 | 248.9 | 1.0 | 0.9482 | +0.2824 |  |
| PASS | `only_state_elementary_seed2` | 84 | 49 | 241.4 | 1.0 | 0.9497 | +0.2839 |  |
| PASS | `simulated_elementary` | None | 40 | None | 1.0 | 1.0 | +0.3342 |  |
| PASS | `simulated_elementary_on_elementary_w32_test` | None | 40 | None | 1.0 | 1.0 | +0.3361 |  |
| PASS | `step_brians_brain_16` | 60 | 59 | 22.2 | 1.0 | 1.0 | +0.0722 |  |
| PASS | `step_crystal_growth_16` | 60 | 57 | 19.0 | 1.0 | 1.0 | +0.5966 |  |
| PASS | `step_cyclic_16` | 60 | 57 | 11.9 | 1.0 | 1.0 | +0.2210 |  |
| PASS | `step_diffusion_16` | 60 | 57 | 12.4 | 0.9984 | 0.8971 | +0.5864 |  |
| PASS | `step_elementary` | 40 | 40 | 27.0 | 1.0 | 1.0 | +0.3342 |  |
| PASS | `step_elementary_on_elementary_w32_test` | None | 40 | None | 1.0 | 1.0 | +0.3361 |  |
| PASS | `step_epidemic_16` | 60 | 58 | 9.7 | 1.0 | 1.0 | +0.0069 |  |
| WARN | `step_falling_sand_16` | 60 | 57 | 12.1 | 0.9785 | 0.7507 | -0.0003 | 1-step cell accuracy 0.978 < 0.99 |
| PASS | `step_falling_sand_16_l2` | 100 | 94 | 22.1 | 0.9908 | 0.8071 | +0.0560 |  |
| PASS | `step_forest_fire_16` | 60 | 58 | 17.0 | 1.0 | 1.0 | +0.0453 |  |
| PASS | `step_game_of_life_16` | 60 | 59 | 12.6 | 1.0 | 1.0 | +0.1353 |  |
| PASS | `step_sandpile_16` | 60 | 59 | 9.8 | 1.0 | 0.8853 | +0.2987 |  |
| PASS | `step_sandpile_16_l2` | 100 | 100 | 23.3 | 1.0 | 0.8853 | +0.2987 |  |
| PASS | `step_traffic_w16` | 60 | 56 | 14.3 | 1.0 | 1.0 | +0.1904 |  |
| PASS | `step_voter_16` | 60 | 59 | 19.7 | 1.0 | 1.0 | +0.3703 |  |
