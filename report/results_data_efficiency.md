## Validation data efficiency

PPO (4 frames) reached 80% in 2/5 seeds (mean normalized AUC 0.562). Recurrent PPO reached 80% in 1/5 seeds (mean normalized AUC 0.468). Recurrent PPO + occupancy prediction reached 80% in 0/5 seeds (mean normalized AUC 0.331). The paired method-3 minus method-2 mean AUC difference was -0.137 (95% seed-bootstrap interval [-0.215, -0.077]). AUC averages validation success between the first and last logged evaluations. Runs below the threshold throughout are retained in the per-seed table.

| Method | Seed | First step at 80% | Normalized AUC | Final validation success |
| --- | ---: | ---: | ---: | ---: |
| ppo4 | 1 | 4812800 | 0.603 | 77.8% |
| ppo4 | 2 | 5017600 | 0.600 | 77.4% |
| ppo4 | 3 | not reached | 0.510 | 74.7% |
| ppo4 | 4 | not reached | 0.516 | 74.3% |
| ppo4 | 5 | not reached | 0.578 | 76.7% |
| rppo | 1 | not reached | 0.494 | 68.4% |
| rppo | 2 | 5427200 | 0.577 | 76.4% |
| rppo | 3 | not reached | 0.388 | 55.9% |
| rppo | 4 | not reached | 0.374 | 63.9% |
| rppo | 5 | not reached | 0.509 | 77.8% |
| rppo_aux | 1 | not reached | 0.364 | 62.5% |
| rppo_aux | 2 | not reached | 0.285 | 52.1% |
| rppo_aux | 3 | not reached | 0.320 | 55.9% |
| rppo_aux | 4 | not reached | 0.312 | 52.8% |
| rppo_aux | 5 | not reached | 0.376 | 67.7% |

| Seed | Method 3 minus method 2 normalized AUC |
| ---: | ---: |
| 1 | -0.130 |
| 2 | -0.292 |
| 3 | -0.069 |
| 4 | -0.061 |
| 5 | -0.133 |

Run `python scripts/learning_curves.py` to regenerate the figure and tables.
