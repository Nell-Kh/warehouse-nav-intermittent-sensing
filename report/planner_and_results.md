# Motion prediction and planning

The robot can wait for a worker to clear an aisle or take a detour. Method 4 estimates where workers will be when the robot arrives, takes the first action of its plan and replans at every step.

## Tracking anonymous workers

We represent the positions and headings of all four workers with 300 joint particles, following the sampling approach of [Gordon et al. (1993)](https://doi.org/10.1049/ip-f-2.1993.0015). A detection gives a cell, without an identity or count. If two workers share a cell, that particle contributes its weight only once to the cell’s occupancy probability.

At a junction with k ≥ 2 forward options, the preferred move has probability p + (1 − p)/k. Each alternative has probability (1 − p)/k. Maximizing the likelihood of these moves across 20,000 training scenarios gave p̂ = 0.758. We used this single estimate at every test setting.

Each visible cell that disagrees with a particle multiplies its weight by 0.001. After normalization, an effective sample size below 150 triggers systematic resampling. We then repair positions that contradict visible cells. During outages, we advance the particles using the motion model alone.

## Time-expanded A* and references

We search over cells and arrival times, allowing a one-step wait or a move to a free neighbor. [Phillips and Likhachev (2011)](https://doi.org/10.1109/ICRA.2011.5980306) group safe times into intervals. We estimate the risk at each step. For occupancy probability q, the penalty is −4 ln(min(1, 1 − q + 0.000001)). Each action costs one step plus the arrival penalty. Moves also incur the destination’s previous-step penalty to account for possible swaps.

Static distance to the goal estimates the remaining cost. We prioritize paths that can still meet the deadline and exclude first steps into certain occupancy. Validation selected a three-step horizon and weight 4 across 12 settings.

Last-seen A* avoids cells remembered as occupied. Freeze waits through outages and otherwise follows last-seen A*. Privileged A* sees all current worker positions. Workers move simultaneously with the robot, so even this reference can collide.

---

# Navigation results

We crossed 100 held-out base scenarios with four rule-adherence probabilities and six sensing conditions. Four-frame PPO (PPO4), recurrent PPO (RPPO) and its auxiliary variant each used five validation-selected checkpoints, one per training seed. The planner and three references each ran once. The 19 runs covered 45,600 episodes.

**Table 1. Test outcomes across all sensing conditions.** Rates and steps are means of run-level values. Steps include successes only. Percentages round independently.

| Controller | Success | Collision | Deadline | Steps |
|---|---:|---:|---:|---:|
| 1. PPO4 | 80.11% | 17.57% | 2.33% | 19.08 |
| 2. RPPO | 70.48% | 22.95% | 6.57% | 19.64 |
| 3. RPPO Aux | 60.54% | 27.54% | 11.92% | 21.34 |
| 4. Motion planner | 86.96% | 13.04% | 0.00% | 16.34 |
| Last-seen A* | 80.63% | 19.25% | 0.13% | 16.60 |
| Privileged A* | 85.50% | 14.50% | 0.00% | 16.73 |
| Freeze | 64.29% | 27.17% | 8.54% | 23.31 |

The planner reached 2,087 of 2,400 goals. It led PPO4, the strongest learned method, by 6.85 percentage points and had 35 fewer collisions than privileged A*. PPO4 and last-seen A* had similar success rates. PPO4 collided less often but missed more deadlines.

## Does the timing of outages matter?

With 40% of readings missing in expectation, freeze recorded 63.75% success, 31.50% collisions and 4.75% deadlines under [scattered outages](figures/outage_comparison.png). Across the four consecutive durations these rates were 58.75%, 29.69% and 11.56%. Eight-step blocks produced the most deadline failures. Freeze reached 48.50% of goals, collided in 28.50% of episodes and ran out of time in 23.00%.

With [uninterrupted sensing](figures/no_outage_control.png), the planner’s success, collision and deadline rates changed from 82%, 18% and 0% at p = 0.5 to 100%, 0% and 0% at p = 1. Worker predictability therefore matters even with the sensor on.

---

# Outage duration and worker motion

![Success heatmaps for seven controllers](figures/success_heatmaps.png)

**Figure 1. Success by consecutive outage duration and rule adherence.** Each cell uses the same 100 bases. The [collision](figures/collision_heatmaps.png) and [deadline](figures/deadline_heatmaps.png) heatmaps use the same scale.

At d = 11 the planner recorded 70% success, 30% collisions and 0% deadlines at p = 0.5. At p = 1 these rates were 90%, 10% and 0%.

---

# How consistent were the differences?

![Differences in success between controllers](figures/success_differences.png)

**Figure 2. Success differences in percentage points.** RPPO Aux trailed RPPO and RPPO trailed PPO4 in all 16 cells. Intervals excluded zero in four cells per comparison. The planner led PPO4 in 15 cells, with three intervals excluding zero.

For each cell, we drew 10,000 percentile bootstrap samples. Each draw shared the same resampled bases across all runs. We paired training seeds for methods 3 and 2, sampled them independently for 2 and 1, and kept the planner’s one run. Learned comparisons use 95% intervals. We divided the 5% error rate by three for the planner comparison because we chose PPO4 by overall test performance. We did not adjust across cells.

**Table 2. PPO4 minus planner.** Success by PPO4 seed (1–5) and the single planner rate are percentages. Differences and adjusted intervals are in points.

| d | p | PPO4 seeds | Planner | Gap | Interval |
|---:|---:|---|---:|---:|---:|
| 2 | 0.7 | 84, 77, 79, 75, 82 | 92 | −12.6 | [−22.0, −3.4] |
| 11 | 0.5 | 73, 66, 75, 70, 69 | 70 | +0.6 | [−11.0, +12.2] |

For the first row, PPO4 recorded 79.4% success, 18.6% collisions and 2.0% deadlines against the planner’s 92%, 8% and 0%. In the second, PPO4 recorded 70.6%, 26.6% and 2.8% against 70%, 30% and 0%. Its small lead there remains uncertain.

Five seeds limit precision [as discussed by Agarwal et al. (2021)](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). The [full intervals and seed values](figures/difference_by_seed.csv) accompany the [three outcomes for every seed](figures/navigation_by_seed.csv).

---

# Learning and prediction

## Validation data efficiency

We summarized each [validation curve](results_data_efficiency.md) by trapezoidal area divided by the logged step range. We chose the 60% threshold after training and retained 80% as a secondary benchmark. Neither threshold determined checkpoint selection.

**Table 3. Validation learning.** Counts show how many seeds ever reached each success threshold. AUC is the mean normalized area over five seeds.

| Method | AUC | Reached 60% | Reached 80% |
|---|---:|---:|---:|
| PPO4 | 0.562 | 5/5 | 2/5 |
| RPPO | 0.468 | 5/5 | 1/5 |
| RPPO Aux | 0.331 | 2/5 | 0/5 |

The median first crossing of 60% took 1.89 million steps for PPO4 and 2.51 million for RPPO. Three RPPO Aux seeds never reached it.

The RPPO Aux minus RPPO AUC differences for seeds 1–5 were −0.130, −0.292, −0.069, −0.061 and −0.133. The mean was −0.137 with a paired 95% bootstrap interval of [−0.215, −0.077]. Method 3 also had a [weaker tuning result and slower early curriculum progress](methodology_learned.md), so this gap cannot isolate the effect of the auxiliary loss.

## Occupancy prediction

On [300 shared freeze replays](https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing/blob/fab0196dc1206300773c7e244f3151f4925b39de/report/results_prediction.md), both predictors ranked hidden cells in the same 9 × 9 neighborhood. Only about 2.5% contained a worker. The tracker achieved average precision (AP) of 0.339 and area under the ROC curve (AUROC) of 0.796. Method 3 averaged 0.052 and 0.688 across five seeds. Random scores gave 0.025 and 0.506.

The shared replays contain observations from a different controller. On their own trajectories, the tracker scored 0.320 AP and 0.774 AUROC, while method 3 averaged 0.073 and 0.715. The auxiliary head ranked hidden cells above chance, but that signal did not yield a navigation advantage in these runs.
