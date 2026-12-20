# Discussion

## When did predictive memory help?

Our research question asked when predictive memory improves navigation under intermittent sensing. The answer depends on the kind of memory. Explicit prediction helped when the workers were predictable. Learned memory, at our training budget, did not help anywhere.

The numbers below are test success rates, averaged over the four values of `p` or over the six sensing conditions. The per-cell values and intervals are in the navigation results.

| Sensing condition | PPO4 | RPPO | RPPO Aux | Planner | Last-seen A* | Privileged A* | Freeze |
|---|---:|---:|---:|---:|---:|---:|---:|
| No outage | 87.1 | 77.1 | 66.3 | 93.8 | 87.0 | 85.5 | 87.0 |
| Scattered | 80.0 | 68.9 | 59.2 | 89.2 | 81.8 | 85.5 | 63.7 |
| d = 2 | 78.5 | 69.5 | 58.6 | 87.0 | 80.0 | 85.5 | 65.8 |
| d = 4 | 77.3 | 69.5 | 59.1 | 85.8 | 76.2 | 85.5 | 65.5 |
| d = 8 | 79.8 | 69.8 | 60.1 | 82.8 | 78.5 | 85.5 | 48.5 |
| d = 11 | 78.0 | 68.0 | 60.0 | 83.2 | 80.2 | 85.5 | 55.2 |

| Rule adherence | PPO4 | RPPO | RPPO Aux | Planner | Last-seen A* | Privileged A* | Freeze |
|---|---:|---:|---:|---:|---:|---:|---:|
| p = 0.5 | 73.3 | 66.1 | 57.1 | 76.3 | 78.7 | 80.0 | 60.3 |
| p = 0.7 | 79.9 | 70.4 | 60.6 | 88.8 | 76.0 | 84.0 | 61.8 |
| p = 0.9 | 80.9 | 70.8 | 60.2 | 90.0 | 83.2 | 88.0 | 65.7 |
| p = 1.0 | 86.3 | 74.6 | 64.3 | 92.7 | 84.7 | 90.0 | 69.3 |

**Predicting motion matters more than seeing.** With the sensor always on, the planner succeeded in 93.8% of scenarios and privileged A*, which sees every worker at every step but does not predict them, in 85.5%. Seeing where the workers are is not enough: workers move at the same time as the robot, so a plan that is safe for the current positions can still collide. This matches the calibration pilot, where the references failed mainly for lack of prediction although a collision-free path existed in almost every scenario (Appendix A).

**Longer outages reduce the advantage of prediction.** The planner's success fell from 89.2% with scattered outages to 82.8% at d = 8 and 83.2% at d = 11. Its lead over PPO4 shrank from 8.6 points at d = 2 to 3.0 points at d = 8 (means over `p`). During a long outage the tracker can only propagate its particles with the motion model, so its belief spreads out and the planner has less to gain from it. Privileged A* is unaffected by outages by construction, and with long outages it was as good as or better than the planner.

**Prediction needs predictable workers.** From p = 0.5 to p = 1.0 the planner gained 16.4 points, last-seen A* 6.0 and privileged A* 10.0. At p = 0.5 the planner was the worst of the three (76.3% against 78.7% and 80.0%), and the single cell where PPO4 had a higher point estimate than the planner was d = 11, p = 0.5 (70.6% against 70%, interval including zero). The planner uses one fitted value, p̂ = 0.758, at every test setting. A likely explanation, which we did not test separately, is that at p = 0.5 its predictions are confidently wrong, while at p ≥ 0.7 they are close to the truth.

**Learned memory did not help.** Four-frame PPO beat both recurrent policies on average, and RPPO beat RPPO Aux, in all 16 consecutive-outage cells. PPO4's success hardly changed with `d` (77.3–79.8%), the same pattern as last-seen A*, and its overall success (80.11%) was within one point of last-seen A* (80.63%). This suggests that the learned policies mostly react to what they currently see rather than carry a useful prediction through an outage. The recurrent policies had memory but did not learn to use it better than a four-frame window within six million steps.

**The auxiliary loss did not make method 3 better.** Method 3's prediction head ranks hidden cells above chance (AUROC 0.69) but far below the planner's tracker (0.80), and on its own trajectories it improves only to 0.72. Its navigation was the weakest of the learned methods. We cannot attribute this to the auxiliary loss alone: method 3 also had a weaker tuning result and slower early curriculum progress (learned-method methodology). What we can say is that, at this budget, adding the loss did not produce a policy that predicts well or navigates well.

**Waiting is costly.** The freeze heuristic was the worst controller with outages, and worst at d = 8 (48.5%), where waiting through long blocks both wastes time and leaves the robot standing in the path of workers. This is a deliberate version of the "freezing robot" problem described by Trautman and Krause (2010).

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
