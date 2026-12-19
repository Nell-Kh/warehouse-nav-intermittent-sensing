## Validation data efficiency

At least one seed of each method reached the 60% primary threshold. Each cell below counts seeds that reached the threshold at a logged evaluation. All five seeds per method remain in the denominator.

| Threshold | Role | PPO4 | RPPO | RPPO Aux |
| --- | --- | --- | --- | --- |
| 60% | primary | 5/5 | 5/5 | 2/5 |
| 80% | secondary | 2/5 | 1/5 | 0/5 |

| Method | Mean normalized AUC | Mean final validation success |
| --- | --- | --- |
| ppo4 | 0.562 | 76.2% |
| rppo | 0.468 | 68.5% |
| rppo_aux | 0.331 | 58.2% |

The paired method-3 minus method-2 mean AUC difference was -0.137 (95% seed-bootstrap interval [-0.215, -0.077]). AUC averages validation success between the first and last logged evaluations.

| Method | Seed | First step at 60% | First step at 80% | Normalized AUC | Final validation success |
| --- | --- | --- | --- | --- | --- |
| ppo4 | 1 | 1843200 | 4812800 | 0.603 | 77.8% |
| ppo4 | 2 | 1894400 | 5017600 | 0.600 | 77.4% |
| ppo4 | 3 | 2457600 | not reached | 0.510 | 74.7% |
| ppo4 | 4 | 2457600 | not reached | 0.516 | 74.3% |
| ppo4 | 5 | 1792000 | not reached | 0.578 | 76.7% |
| rppo | 1 | 2508800 | not reached | 0.494 | 68.4% |
| rppo | 2 | 2150400 | 5427200 | 0.577 | 76.4% |
| rppo | 3 | 5376000 | not reached | 0.388 | 55.9% |
| rppo | 4 | 5427200 | not reached | 0.374 | 63.9% |
| rppo | 5 | 2201600 | not reached | 0.509 | 77.8% |
| rppo_aux | 1 | 4812800 | not reached | 0.364 | 62.5% |
| rppo_aux | 2 | not reached | not reached | 0.285 | 52.1% |
| rppo_aux | 3 | not reached | not reached | 0.320 | 55.9% |
| rppo_aux | 4 | not reached | not reached | 0.312 | 52.8% |
| rppo_aux | 5 | 5120000 | not reached | 0.376 | 67.7% |

| Seed | Method 3 minus method 2 normalized AUC |
| --- | --- |
| 1 | -0.130 |
| 2 | -0.292 |
| 3 | -0.069 |
| 4 | -0.061 |
| 5 | -0.133 |

Run `python scripts/learning_curves.py --report report/results_data_efficiency.md` to regenerate this report, the figure and the tables.
