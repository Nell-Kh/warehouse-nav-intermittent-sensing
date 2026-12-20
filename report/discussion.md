# Discussion

## When did predictive memory help?

Our research question asked when predictive memory improves navigation under intermittent sensing. The answer depends on the kind of memory. Explicit prediction helped when the workers were predictable. Learned memory, at our training budget, did not help anywhere.

The numbers below are test success rates in percent, averaged over the four values of `p` or over the six sensing conditions. Learned methods are means of their five seeds. The per-cell values and intervals are in the navigation results.

| Sensing condition | PPO4 | RPPO | RPPO Aux | Planner | Last-seen A* | Privileged A* | Freeze |
|---|---:|---:|---:|---:|---:|---:|---:|
| No outage | 87.05 | 77.15 | 66.30 | 93.75 | 87.00 | 85.50 | 87.00 |
| Scattered | 80.05 | 68.90 | 59.20 | 89.25 | 81.75 | 85.50 | 63.75 |
| d = 2 | 78.45 | 69.55 | 58.60 | 87.00 | 80.00 | 85.50 | 65.75 |
| d = 4 | 77.30 | 69.45 | 59.10 | 85.75 | 76.25 | 85.50 | 65.50 |
| d = 8 | 79.75 | 69.85 | 60.05 | 82.75 | 78.50 | 85.50 | 48.50 |
| d = 11 | 78.05 | 68.00 | 60.00 | 83.25 | 80.25 | 85.50 | 55.25 |

| Rule adherence | PPO4 | RPPO | RPPO Aux | Planner | Last-seen A* | Privileged A* | Freeze |
|---|---:|---:|---:|---:|---:|---:|---:|
| p = 0.5 | 73.30 | 66.10 | 57.07 | 76.33 | 78.67 | 80.00 | 60.33 |
| p = 0.7 | 79.93 | 70.40 | 60.57 | 88.83 | 76.00 | 84.00 | 61.83 |
| p = 0.9 | 80.93 | 70.83 | 60.20 | 90.00 | 83.17 | 88.00 | 65.67 |
| p = 1.0 | 86.27 | 74.60 | 64.33 | 92.67 | 84.67 | 90.00 | 69.33 |

**Predicting motion matters more than seeing.** With the sensor always on, the planner succeeded in 93.75% of scenarios and privileged A*, which sees every worker at every step but does not predict them, in 85.50%. Seeing where the workers are is not enough: workers move at the same time as the robot, so a plan that is safe for the current positions can still collide. This matches the calibration pilot, where the references failed mainly for lack of prediction although a collision-free path existed in almost every scenario (Appendix A).

**Longer outages reduce the advantage of prediction.** The planner's success fell from 89.25% with scattered outages to 82.75% at d = 8 and 83.25% at d = 11. Its lead over PPO4 shrank from 8.55 points at d = 2 to 3.00 points at d = 8 (means over `p`). During a long outage the tracker can only propagate its particles with the motion model, so its belief spreads out and the planner has less to gain from it. Privileged A* is unaffected by outages by construction, and with long outages it was as good as or better than the planner.

**Prediction needs predictable workers.** From p = 0.5 to p = 1.0 the planner gained 16.33 points, last-seen A* 6.00 and privileged A* 10.00. At p = 0.5 the planner was the worst of the three (76.33% against 78.67% and 80.00%), and the single cell where PPO4 had a higher point estimate than the planner was d = 11, p = 0.5 (70.6% against 70%, interval including zero). The planner uses one fitted value, p̂ = 0.758, at every test setting. A likely explanation, which we did not test separately, is that at p = 0.5 its predictions are confidently wrong, while at p ≥ 0.7 they are close to the truth.

**Learned memory did not help.** Four-frame PPO beat both recurrent policies on average, and RPPO beat RPPO Aux, in all 16 consecutive-outage cells. PPO4's success hardly changed with `d` (77.30–79.75%), the same pattern as last-seen A*, and its overall success (80.11%) was 0.52 points below last-seen A* (80.63%). This suggests that the learned policies mostly react to what they currently see rather than carry a useful prediction through an outage. The recurrent policies had memory but did not learn to use it better than a four-frame window within six million steps.

**The auxiliary loss did not make method 3 better.** Method 3's prediction head ranks hidden cells above chance (AUROC 0.69) but far below the planner's tracker (0.80), and on its own trajectories it improves only to 0.72. Its navigation was the weakest of the learned methods. We cannot attribute this to the auxiliary loss alone: method 3 also had a weaker tuning result and slower early curriculum progress (learned-method methodology). What we can say is that, at this budget, adding the loss did not produce a policy that predicts well or navigates well.

**Waiting is costly.** The freeze heuristic was the worst controller with outages, and worst at d = 8 (48.50%), where waiting through long blocks both wastes time and leaves the robot standing in the path of workers. This is a deliberate version of the "freezing robot" problem described by Trautman and Krause (2010).

## Relation to existing work

The task is a POMDP in the sense of Kaelbling et al. (1998): during an outage the robot must act on a belief built from its history. The planner keeps that belief explicitly with a particle filter (Gordon et al., 1993) and plans over time like safe-interval planning (Phillips and Likhachev, 2011), while the learned methods must learn an implicit belief. Recurrent model-free RL has been reported as a strong baseline across many partially observable tasks (Ni et al., 2022). In our setting it did not beat a four-frame history; the training budget, the sparse goal signal that needed a curriculum, and the anonymous, short-lived worker detections are likely reasons, but we did not test them separately. Following Agarwal et al. (2021), we report every seed beside the intervals, because five training runs cannot settle small differences between learned methods.

## Limitations

- **Five training seeds and one CPU budget.** Each learned run had 6M environment steps. Ten of the fifteen selected checkpoints come from the last 0.5M steps, so the policies were probably still improving.
- **Method 3 is confounded with its tuning.** Its best tuning trial was much weaker than the other methods' (24.7% against 51.0% and 44.8% validation success at 1M steps), so the auxiliary-loss result cannot be separated from tuning.
- **The planner knows the structure of the worker model.** It knows the number of workers, the turn rule and that workers ignore the robot; only `p` is estimated. The learned methods know none of this. The comparison is between learning from scratch and planning with a correct model family, not between equally informed methods.
- **One environment size.** All results use a 15 × 15 warehouse with four workers at speed 1; other densities or speeds may change the ranking.
- **Thresholds chosen after the runs.** The 60% data-efficiency threshold was chosen after training; 80% is reported as well. It did not affect checkpoint selection or test results.
- **Prediction quality on replays.** The main prediction comparison uses the freeze heuristic's trajectories, which neither predictor generated; the own-trajectory check gave the same ranking.

# Conclusion

Under intermittent sensing, prediction helped the robot more than seeing did, but only when it was explicit and the workers were predictable. A tracker with a motion model and a time-expanded planner reached 86.96% test success, above privileged A* (85.50%) and the best learned policy (80.11%). Its advantage was largest with short outages and rule-following workers, and disappeared with long outages and workers that turn at random half the time. Learned memory did not reach this: within our budget, neither an LSTM nor an LSTM trained to predict occupancy improved on a four-frame history, and the auxiliary head's predictions stayed weak. Making learned memory useful here would likely need a larger training budget, equal tuning effort for the auxiliary variant, and possibly prediction targets that stay informative through longer outages.
