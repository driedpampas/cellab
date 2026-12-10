# Trained model checkpoints for the GUI and demos

Committed `best.pt` weights (without optimizer states; `AnswerNet` weights stored in `fp16` to save disk space,
loaded into `fp32` on CPU/GPU) so `streamlit run gui/app.py` works out of the box on a fresh clone.
Populated from the final **v4** Colab L4 run (`cellab_results_v4`) for all **17 automata**.
`step_falling_sand_16` uses the improved 2-layer `step_falling_sand_16_l2` checkpoint (99.1% 1-step accuracy).

| Folder | Kind | Dataset | Width / Layers | Parameters | Best epoch | Size |
|---|---|---|---|---:|---:|---:|
| `answers_brians_brain_16` | `answers` | `brians_brain_16` | w=192 | 3,228,875 | 18 | 6.18 MB |
| `answers_crystal_growth_16` | `answers` | `crystal_growth_16` | w=192 | 3,225,097 | 75 | 6.17 MB |
| `answers_cyclic_16` | `answers` | `cyclic_16` | w=192 | 3,232,653 | 15 | 6.18 MB |
| `answers_diffusion_16` | `answers` | `diffusion_16` | w=192 | 3,221,319 | 75 | 6.16 MB |
| `answers_ecosystem_16` | `answers` | `ecosystem_16` | w=192 | 3,234,381 | 71 | 6.19 MB |
| `answers_elementary` | `answers` | `elementary_w16` | w=384 | 5,248,329 | 24 | 10.03 MB |
| `answers_epidemic_16` | `answers` | `epidemic_16` | w=192 | 3,236,431 | 77 | 6.19 MB |
| `answers_falling_sand_16` | `answers` | `falling_sand_16` | w=192 | 3,232,653 | 74 | 6.18 MB |
| `answers_forest_fire_16` | `answers` | `forest_fire_16` | w=192 | 3,228,875 | 41 | 6.18 MB |
| `answers_forest_fire_regrowth_16` | `answers` | `forest_fire_regrowth_16` | w=192 | 3,228,875 | 23 | 6.18 MB |
| `answers_game_of_life_16` | `answers` | `game_of_life_16` | w=192 | 3,225,097 | 34 | 6.17 MB |
| `answers_langtons_ant_16` | `answers` | `langtons_ant_16` | w=192 | 3,228,553 | 74 | 6.18 MB |
| `answers_predator_prey_16` | `answers` | `predator_prey_16` | w=192 | 3,232,331 | 30 | 6.18 MB |
| `answers_sandpile_16` | `answers` | `sandpile_16` | w=192 | 3,447,999 | 74 | 6.59 MB |
| `answers_schelling_16` | `answers` | `schelling_16` | w=192 | 3,228,875 | 33 | 6.18 MB |
| `answers_traffic_w16` | `answers` | `traffic_w16` | w=192 | 1,451,017 | 48 | 2.79 MB |
| `answers_voter_16` | `answers` | `voter_16` | w=192 | 3,225,097 | 23 | 6.17 MB |
| `step_brians_brain_16` | `step` | `brians_brain_16` | w=64, L=1 | 10,307 | 59 | 44 KB |
| `step_crystal_growth_16` | `step` | `crystal_growth_16` | w=64, L=1 | 9,666 | 57 | 41 KB |
| `step_cyclic_16` | `step` | `cyclic_16` | w=64, L=1 | 10,948 | 57 | 46 KB |
| `step_diffusion_16` | `step` | `diffusion_16` | w=64, L=1 | 9,025 | 57 | 39 KB |
| `step_elementary` | `step` | `elementary_w16` | w=64, L=1 | 10,434 | 40 | 44 KB |
| `step_epidemic_16` | `step` | `epidemic_16` | w=64, L=1 | 11,589 | 58 | 49 KB |
| `step_falling_sand_16` | `step` | `falling_sand_16` | w=64, L=2 | 47,876 | 94 | 191 KB |
| `step_forest_fire_16` | `step` | `forest_fire_16` | w=64, L=1 | 10,307 | 58 | 44 KB |
| `step_game_of_life_16` | `step` | `game_of_life_16` | w=64, L=1 | 9,666 | 59 | 41 KB |
| `step_sandpile_16` | `step` | `sandpile_16` | w=64, L=1 | 47,485 | 59 | 189 KB |
| `step_traffic_w16` | `step` | `traffic_w16` | w=64, L=1 | 8,898 | 56 | 38 KB |
| `step_voter_16` | `step` | `voter_16` | w=64, L=1 | 9,666 | 59 | 41 KB |

Total: 29 checkpoints (106.7 MB) covering all 17 automata.
