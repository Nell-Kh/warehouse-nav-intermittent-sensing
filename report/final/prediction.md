Every predictor reads the same observation sequence: the freeze-heuristic robot replayed on 300 test scenarios (50 test bases, each under all six sensing conditions at one rule adherence, cycling through the four values). Scores are compared with the true worker positions on the hidden cells of the 9×9 area around the robot, the target method 3 trains on. Both metrics depend only on how the scores rank the cells, so calibration does not matter. Method 3 is reported as the mean ± SD of its five seeds. About 2.5% of hidden cells hold a worker, so random ranking gives AP ≈ 0.025 and AUROC 0.5.

| Predictor | AP, all | AUROC, all | AUROC, sensor off | AUROC, outside window | AUROC, own trajectories |
|---|---:|---:|---:|---:|---:|
| Planner tracker | 0.339 | 0.796 | 0.841 | 0.746 | 0.774 |
| Method 3 head (5 seeds) | 0.052 ± 0.003 | 0.688 ± 0.006 | 0.699 | 0.671 | 0.715 ± 0.006 |
| Last-seen memory | 0.025 | 0.500 | 0.500 | 0.500 | — |
| Random scores | 0.025 | 0.503 | 0.500 | 0.506 | — |

![Precision–recall curves on the freeze-heuristic replays for all hidden cells, cells hidden by an outage, and cells outside the window.](../figures/prediction_pr_curves.png)

The planner's tracker ranks hidden cells far better than method 3's auxiliary head. Method 3 is consistent across seeds and clearly above chance, so the head learned some structure, but beyond the first few percent of recall its precision stays below about 0.15. The tracker knows the worker count, the turn rule and p̂; method 3 has to learn all of this from a weak, sparse signal (λ = 0.0945). Last-seen memory is at chance: workers move every step, so the cell where one was last seen is almost always empty by now. Both predictors have higher AUROC when the sensor is off than on the cells just outside the window.

The replays come from a controller neither predictor generated, so there is some distribution shift. Scored on its own method's trajectories (the tracker on the motion planner's episodes, each method-3 seed on its own), method 3 improves only slightly and the ranking is unchanged, so the shift explains little of the gap.
