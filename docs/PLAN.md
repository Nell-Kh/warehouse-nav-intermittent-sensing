# Plan

Decisions, finished work and how the course guideline is covered.

## Where the work is tracked

From 2026-11-25 every task is a GitHub issue (`ENV-*`, `RL-*`, `EVAL-*`, `TEAM-*`) with an owner, a due date and what "done" means. The timeline is in [SPEC §8](SPEC.md#8-timeline) and the lanes in [SPEC §7](SPEC.md#7-team).

## Decisions (2026-11-25)

| Decision | Choice | SPEC |
|---|---|---|
| Robot moves into a shelf or wall | Stays in place | §2.2 |
| Worker speed | 1 cell per step | §2.3 |
| Observation layout | Full-map channels | §2.6 |
| Outage schedule | Uniform placement, block count rounded at random | §2.7 |
| Worker start positions | Not within Manhattan distance 2 of the robot's start | §2.8 |
| No-outage share of training episodes | 10% | §2.8 |
| Previous action as network input | No | §5 |
| Evaluation action of learned methods | Sampled, seeded per scenario | §5 |
| Presentation length | 15 minutes, 10 from 2026-12-21 at the lecturer's request | §8 |
| PR approval | Any teammate in their own lane; Nell for environment, interfaces and SPEC | CONTRIBUTING |

## Done before the lanes

- [x] Repo, spec, plan, contribution rules (Nell)
- [x] Grid, robot, workers, collisions, deadline, reward (Nell)
- [x] Sensor outages, scattered and consecutive, same `f` (Nell)
- [x] Observation encoding per SPEC §2.6 (Nell)

## Milestones

- [x] Week 1, simulator: environment, layouts, scenario splits with committed hashes, replay tests (ENV-1 to ENV-4)
- [x] Checkpoint Dec 2: PPO core and episode runner merged
- [x] Checkpoint Dec 9: the planner's tracker passes its tests

## Simulator and references

- [x] ENV-1 (#10): Episode environment, Scenario and WarehouseEnv (Nell)
- [x] ENV-2 (#11): Warehouse layout generator (Nell)
- [x] ENV-3 (#12): Scenario generator, the four splits and committed hashes (Nell)
- [x] ENV-4 (#13): Replay and determinism tests (Nell)
- [x] ENV-5 (#14): Last-seen A\* and privileged A\* (Nell)
- [x] ENV-6 (#15): Freeze heuristic (Nell)
- [x] ENV-7 (#16): Calibration pilot, SPEC §10 locked (Nell)
- [x] ENV-9 (#18): Fit `p̂` on the training mix (Nell)
- [x] ENV-8 (#17): Rendering, the report's environment figures and the demo video, method 1 vs method 3 on a long-outage test scenario (`python scripts/make_demo_video.py`, Nell)
- [x] ENV-10 (#19): Prediction quality of the planner's tracker and the five method-3 checkpoints on test replays, plus each on its own trajectories (`python scripts/prediction_quality.py`, `report/results_prediction.md`, Nell)
- [x] ENV-11 (#20): Report sections: overview and main findings, problem formulation, environment, calibration-pilot appendix (`report/overview_problem_environment.md`, Nell)

## Planner and evaluation

- [x] EVAL-1 (#32): Controller interface, episode runner and replay recording (Mohammed)
- [x] EVAL-2 (#33): Results CSV schemas, validation and file I/O (Mohammed)
- [x] EVAL-3 (#34): Navigation outcome rates and success-only steps to goal per run (Mohammed)
- [x] EVAL-4 (#35): Paired and independent bootstrap comparisons, including shared scenario-base resampling (Mohammed)
- [x] EVAL-5 (#36): Navigation figures and tables from episode CSVs (`python scripts/make_figures.py`, Mohammed)
- [x] EVAL-6 (#37): Belief tracker for anonymous workers (Mohammed)
- [x] EVAL-7 (#38): Motion-predicting planner with time-expanded A* and validation tuning (Mohammed)
- [ ] EVAL-8 (#39): [Final test results and figures](../report/results_navigation.md) verified for all 19 runs and 45,600 episodes using the 15 `models-v1` checkpoints. A teammate's fresh-clone reproduction under TEAM-5 (#9) remains pending (Mohammed)
- [ ] EVAL-9 (#40): [Planner methodology and results draft](../report/planner_and_results.md) includes the navigation, validation and prediction sections. Final review and figure numbering with the team are pending (Mohammed)

For the report, show individual seed values beside the intervals. Percentile intervals from only five training seeds can be too narrow (EVAL-4, SPEC §6.3).

## Learned methods

- [x] RL-2 (#22): Four-frame PPO training and seeded evaluation (Zahi)
- [x] RL-3 (#23): CPU timing and the single-machine training budget (Zahi)
- [x] RL-4 (#24): Recurrent PPO and seeded no-outage comparison (Zahi)
- [x] RL-5 (#25): Policy state, validation learning curves and checkpoints (Zahi)
- [x] RL-7 (#27): Recurrent auxiliary occupancy prediction and pairing checks (Zahi)
- [x] RL-8 (#28): Equal-budget Optuna studies and best validation configurations (Zahi)
- [x] RL-9 (#29): Fifteen seeded experiments and selected checkpoint hashes (Zahi)
- [x] RL-10 (#30): Validation data efficiency across all five seeds (Zahi)
- [x] RL-11 (#31): Learned-method methodology with measured tuning and training values (Zahi)

## Team

- [ ] TEAM-2 (#6): [Related-work list](related_work.md). POMDPs and warehouse navigation, and planning and evaluation, are done; the learned-methods entries are pending (Zahi)
- [x] TEAM-3 (#7): [Final report](../report/final_report.pdf), 20 pages plus references, built from the section files by `python report/final/build.py` (Nell)
- [ ] TEAM-4 (#8): Presentation, 10 minutes, and demo video, on December 25 (Nell)
- [x] TEAM-5 (#9): Fresh-clone reproducibility check on 2026-12-21, following the README on a separate Linux machine (Python 3.13) at `ad39fc8`: 536 tests passed, the scenario and 15 checkpoint hashes matched, and `scripts/evaluate.py --split test` regenerated all 19 runs (45,600 episodes, 18 minutes with 2 workers). The four summary tables in `report/figures/` came out byte-identical and the figures pixel-identical; the planner check printed `2087/2400 (86.96%)` (Nell)

## What the guideline grades, and where we cover it

| Guideline item | Where |
|---|---|
| Problem formulation: states, actions, rewards, dynamics | SPEC §2 and the formal POMDP in §2.9, report "Problem Formulation" |
| Algorithm selection, justified | SPEC §3 "Why these algorithms", report "Methodology" |
| Thorough hyperparameter search | Optuna, SPEC §5 |
| Evaluation metrics and comparison of approaches | SPEC §6, including data efficiency (§6.1) |
| Comparison to existing work, limitations | Related-work list (TEAM-2), report "Discussion" |
| Clean, organized, commented code | CONTRIBUTING.md rules, CI lint |
| Reproducibility | Seeds, pre-generated scenarios, README instructions |
| Version control | Feature branches and reviewed PRs, CONTRIBUTING.md |
| All members contribute | Each person commits their own work through PRs |
