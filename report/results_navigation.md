# Navigation on the held-out test set

The motion-predicting planner reached the goal in **2,087 of 2,400 scenarios**. PPO4 led the learned policies in all 16 consecutive-outage cells. Its overall success rates for seeds 1–5 were 81.9%, 80.2%, 80.6%, 79.3% and 78.6%.

## Overall outcomes

| Controller | Success | Collision | Deadline | Steps on success |
|---|---:|---:|---:|---:|
| 1. PPO4 | 80.11% | 17.57% | 2.33% | 19.08 |
| 2. RPPO | 70.48% | 22.95% | 6.57% | 19.64 |
| 3. RPPO Aux | 60.54% | 27.54% | 11.92% | 21.34 |
| 4. Motion-predicting planner | **86.96%** | 13.04% | 0.00% | 16.34 |
| Last-seen A* | 80.63% | 19.25% | 0.13% | 16.60 |
| Privileged A* | 85.50% | 14.50% | 0.00% | 16.73 |
| Freeze heuristic | 64.29% | 27.17% | 8.54% | 23.31 |

Each run covered the same 100 test bases under four worker rule-adherence probabilities and six sensing conditions. We averaged each learned method's five run means equally. Each deterministic controller ran once. This gives 19 runs and 45,600 episodes. Steps to goal exclude failed episodes, so the set of goals contributing to this average varies by controller. Percentages are rounded independently.

![Overall success, collision and deadline rates for all seven controllers](figures/overall_outcomes.png)

The planner led PPO4 by 6.85 percentage points (95% bootstrap interval 3.2 to 10.4). Its overall lead over privileged A* was inconclusive at 1.46 points (−2.3 to 5.6). With uninterrupted sensing, the gap was 8.25 points (4.0 to 12.8). These exploratory 95% intervals resample the 100 bases jointly across runs and the five PPO4 seeds where applicable. For PPO4, adjusting for selection among three learned methods widens the interval to 2.5–11.2 points.

Of the planner's 35 extra successes over privileged A*, 33 came with uninterrupted sensing. Last-seen A* and PPO4 finished within one percentage point of each other, with more collisions for last-seen A* and more deadline failures for PPO4.

## When did prediction help?

![Success for each duration and rule-adherence probability](figures/success_heatmaps.png)

The planner's advantage varied with worker predictability. With two-step outages and rule adherence of 0.7, its success, collision and deadline rates were **92%, 8% and 0%**, compared with **79.4%, 18.6% and 2.0%** for PPO4. With eleven-step outages and rule adherence of 0.5, the same rates were **70%, 30% and 0%** for the planner and **70.6%, 26.6% and 2.8%** for PPO4. This was the only consecutive-outage cell where PPO4 had a higher point estimate, and its interval included zero.

| PPO4 minus planner | PPO4 success by seed (1–5), % | Planner success | Difference in points | Adjusted interval in points |
|---|---|---:|---:|---:|
| d = 2, p = 0.7 | 84, 77, 79, 75, 82 | 92% | −12.6 | [−22.0, −3.4] |
| d = 11, p = 0.5 | 73, 66, 75, 70, 69 | 70% | +0.6 | [−11.0, +12.2] |

![Differences in success with stars marking intervals that exclude zero](figures/success_differences.png)

Of the 16 cells, intervals excluded zero in four for RPPO Aux minus RPPO, four for RPPO minus PPO4, and three for PPO4 minus the planner. All eleven differences were negative. The four RPPO versus PPO4 intervals excluding zero occurred at full rule adherence. The [intervals with individual seeds](figures/difference_by_seed.csv) and the [outcomes by seed](figures/navigation_by_seed.csv) give the underlying values.

We used 10,000 percentile bootstrap draws per comparison, with random seed 0. Within each cell we resampled the 100 bases jointly across runs. We paired training seeds for RPPO Aux and RPPO, drew independent seeds for RPPO and PPO4, and kept the planner's single run fixed across training-seed draws. The two learned-method contrasts use 95% intervals. For the cell comparisons with the planner we selected the learned method by overall test success and divided the 5% error rate by three to account for that choice. These intervals do not adjust across the 16 cells. Five training seeds give limited information about run-to-run variation.

The auxiliary policy's lower mean success cannot be attributed solely to its prediction loss. Its [tuning and early curriculum performance](methodology_learned.md) were weaker, and the [validation learning curves](results_data_efficiency.md) show substantial differences across runs.

## Scattered outages and the no-outage control

![Scattered versus consecutive outages with points for individual runs](figures/outage_comparison.png)

Both patterns had an expected missing fraction of 40%. The freeze heuristic recorded 63.75% success, 31.50% collisions and 4.75% deadlines with scattered outages. Across all four consecutive durations those rates were 58.75%, 29.69% and 11.56%. Waiting was particularly costly at eight consecutive steps, where the rates reached 48.50%, 28.50% and 23.00%. The planner's rates changed from 89.25%, 10.75% and 0% with scattered outages to 82.75%, 17.25% and 0% at eight consecutive steps.

![Success without outages for each value of rule adherence](figures/no_outage_control.png)

Even with uninterrupted sensing, the planner went from 82% success, 18% collisions and 0% deadlines at p = 0.5 to 100%, 0% and 0% at p = 1. Worker motion changes the difficulty of navigation even when the sensor stays on. The last-seen and freeze curves coincide because the freeze rule never triggers in this control.

## Additional outcomes and reproduction

![Collision rates by outage duration and rule adherence](figures/collision_heatmaps.png)

![Deadline rates by outage duration and rule adherence](figures/deadline_heatmaps.png)

The [reproduction instructions](../README.md#reproduce-the-results) use the validation-selected [models-v1 checkpoints](https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing/releases/tag/models-v1). The [overall table](figures/navigation_overall.csv) and [cell contrasts](figures/difference_intervals.csv) retain full precision. Each figure also has a vector PDF with the same filename stem in [figures](figures/).

To reproduce the overall and no-outage intervals from the test CSVs, run this from the repository root. Each call uses seed 0 and 10,000 draws. The final call applies the same selection adjustment as the cell comparisons.

```python
from pathlib import Path

from scripts.make_figures import load_results
from whnav.eval.stats import compare_methods

test = load_results(Path("results"), "test")
for rows, reference, alpha in [
    (test, "ppo4", 0.05),
    (test, "privileged", 0.05),
    (test[test["pattern"] == "none"], "privileged", 0.05),
    (test, "ppo4", 0.05 / 3),
]:
    gap = compare_methods(rows, "planner", reference, resample_bases=True, alpha=alpha)
    print(reference, 100 * gap.mean_difference, [100 * bound for bound in gap.ci])
```
