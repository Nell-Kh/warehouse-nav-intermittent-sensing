## Prediction quality

Every predictor reads the same observation sequence: the freeze-heuristic robot replayed on 300 test scenarios (50 test bases, each under all six sensing conditions at one rule adherence, cycling through the four values). Scores are compared with the true worker positions on the hidden cells of the 9×9 area around the robot, the same target method 3 trains on. Both metrics depend only on how the scores rank the cells, so calibration does not matter (SPEC §6.2).

About 2.5% of hidden cells hold a worker, so a predictor that ranks at random scores AP ≈ 0.025 and AUROC 0.5.

| Predictor | Hidden cells | AP | AUROC |
| --- | --- | ---: | ---: |
| Planner tracker | All hidden cells | 0.339 | 0.796 |
| Method 3, mean ± SD of 5 seeds | All hidden cells | 0.052 ± 0.003 | 0.688 ± 0.006 |
| Last-seen memory | All hidden cells | 0.025 | 0.500 |
| Random scores | All hidden cells | 0.025 | 0.503 |
| Planner tracker | Sensor off | 0.399 | 0.841 |
| Method 3, mean ± SD of 5 seeds | Sensor off | 0.050 ± 0.004 | 0.699 ± 0.009 |
| Last-seen memory | Sensor off | 0.022 | 0.500 |
| Random scores | Sensor off | 0.022 | 0.500 |
| Planner tracker | Outside the 7×7 window | 0.292 | 0.746 |
| Method 3, mean ± SD of 5 seeds | Outside the 7×7 window | 0.056 ± 0.003 | 0.671 ± 0.004 |
| Last-seen memory | Outside the 7×7 window | 0.028 | 0.500 |
| Random scores | Outside the 7×7 window | 0.029 | 0.506 |

| Method 3 seed | AP (all) | AUROC (all) |
| --- | ---: | ---: |
| 1 | 0.049 | 0.681 |
| 2 | 0.055 | 0.692 |
| 3 | 0.054 | 0.697 |
| 4 | 0.049 | 0.683 |
| 5 | 0.052 | 0.689 |

![Precision-recall curves on the freeze-heuristic replays](figures/prediction_pr_curves.png)

The planner's tracker ranks hidden cells far better than method 3's auxiliary head: AP 0.339 against 0.052, AUROC 0.796 against 0.688. Method 3 is consistent across seeds and clearly above chance, so the head learned some structure, but beyond the first few percent of recall its precision stays below about 0.15. The tracker knows the worker count, the turn rule and `p̂`; method 3 has to learn all of this from a weak, sparse signal (`λ = 0.0945`). Last-seen memory is at chance: workers move every step, so the cell where one was last seen is almost always empty by now.

Both predictors have higher AUROC when the sensor is off than on the cells just outside the window.

These replays are inputs method 3 did not generate itself, so there is some distribution shift (SPEC §6.2). As a secondary check, each predictor was also scored on its own method's trajectories on the same 300 scenarios: the tracker on the motion planner's episodes, and each method-3 seed on its own episodes.

| Predictor, own trajectories | Hidden cells | AP | AUROC |
| --- | --- | ---: | ---: |
| Planner tracker | All hidden cells | 0.320 | 0.774 |
| Method 3, mean ± SD of 5 seeds | All hidden cells | 0.073 ± 0.003 | 0.715 ± 0.006 |
| Planner tracker | Sensor off | 0.388 | 0.825 |
| Method 3, mean ± SD of 5 seeds | Sensor off | 0.071 ± 0.003 | 0.728 ± 0.010 |
| Planner tracker | Outside the 7×7 window | 0.258 | 0.720 |
| Method 3, mean ± SD of 5 seeds | Outside the 7×7 window | 0.076 ± 0.005 | 0.697 ± 0.007 |

On its own trajectories method 3 improves slightly (mean AUROC 0.715), so the distribution shift explains only a small part of the gap. The ranking is the same under both protocols.

Run `python scripts/prediction_quality.py` to regenerate these numbers. It needs the checkpoints from the `models-v1` release and writes `results/prediction/`. The full run takes about 6 minutes on one CPU core.
