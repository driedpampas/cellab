# Trained model checkpoints for the GUI and demos

Committed `best.pt` weights (without optimizer states) so `streamlit run gui/app.py` works out of the box
on a fresh clone. Currently populated from the **v2** Colab L4 run (`cellab_results_v2`); update these after
the v3 Colab run (`cellab_results_v3`) finishes.

| Folder | Kind | Dataset | Parameters | Best epoch | Size |
|---|---|---|---:|---:|---:|
| `answers_brians_brain_16` | `answers` | `brians_brain_16` | 883,979 | 26 | 3.39 MB |
| `step_brians_brain_16` | `step` | `brians_brain_16` | 10,307 | 60 | 44 KB |
| `answers_crystal_growth_16` | `answers` | `crystal_growth_16` | 882,025 | 67 | 3.39 MB |
| `step_crystal_growth_16` | `step` | `crystal_growth_16` | 9,666 | 58 | 41 KB |
| `answers_cyclic_16` | `answers` | `cyclic_16` | 885,933 | 11 | 3.40 MB |
| `step_cyclic_16` | `step` | `cyclic_16` | 10,948 | 59 | 46 KB |
| `answers_elementary` | `answers` | `elementary_w16` | 437,865 | 37 | 1.69 MB |
| `step_elementary` | `step` | `elementary_w16` | 10,434 | 39 | 44 KB |
| `answers_epidemic_16` | `answers` | `epidemic_16` | 887,887 | 64 | 3.41 MB |
| `step_epidemic_16` | `step` | `epidemic_16` | 11,589 | 59 | 49 KB |
| `answers_falling_sand_16` | `answers` | `falling_sand_16` | 885,933 | 67 | 3.40 MB |
| `step_falling_sand_16` | `step` | `falling_sand_16` | 10,948 | 56 | 46 KB |
| `answers_forest_fire_16` | `answers` | `forest_fire_16` | 883,979 | 49 | 3.39 MB |
| `step_forest_fire_16` | `step` | `forest_fire_16` | 10,307 | 59 | 44 KB |
| `answers_game_of_life_16` | `answers` | `game_of_life_16` | 882,025 | 37 | 3.39 MB |
| `step_game_of_life_16` | `step` | `game_of_life_16` | 9,666 | 58 | 41 KB |
| `answers_traffic_w16` | `answers` | `traffic_w16` | 437,353 | 52 | 1.69 MB |
| `step_traffic_w16` | `step` | `traffic_w16` | 8,898 | 52 | 38 KB |
| `answers_voter_16` | `answers` | `voter_16` | 882,025 | 37 | 3.39 MB |
| `step_voter_16` | `step` | `voter_16` | 9,666 | 57 | 41 KB |

Total: 20 checkpoints (31.0 MB) covering 10 automata.
