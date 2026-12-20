# Project overview

A warehouse robot that loses its sensor for a few steps must keep moving among people it can no longer see. This project measures when memory that predicts where those people go helps such a robot, compared with a short history of observations or an explicit tracking planner.

## Motivation

Mobile robots in warehouses share aisles with human workers. Their sensors drop out in practice: a shelf or another worker blocks the view, a wireless link loses packets, or a busy onboard computer skips a reading. During such an outage the robot still has to act, using only what it saw before. Whether it should wait, keep going on its last picture of the aisle, or predict where the workers have moved depends on how long the outage lasts and how predictable the workers are.

## Research question

> Under intermittent sensing, when does predictive memory improve warehouse navigation beyond short observation histories and explicit motion-based planning?

Two factors are varied in a controlled way: the **outage duration** `d` (how many consecutive steps the sensor is off, at a fixed overall missing fraction `f`) and the **rule adherence** `p` (how often workers follow a fixed turning rule at intersections instead of choosing at random).

## Methods compared

Four methods receive exactly the same observations:

| # | Method | What it tests |
|---|---|---|
| 1 | PPO with the last 4 frames | A short, fixed history |
| 2 | Recurrent PPO (LSTM) | Learned memory |
| 3 | Recurrent PPO with an auxiliary occupancy-prediction loss | The added benefit of training the memory to predict |
| 4 | Motion-predicting planner (worker tracking + time-expanded A*) | Learned control against explicit tracking and planning |

Three non-learning references frame the results: last-seen A* (assumes workers stay where they were last seen), privileged A* (sees the true worker positions) and a freeze heuristic (waits during every outage).

## Contributions

- **A controlled experiment.** Every method runs on the same pre-generated test scenarios, crossed over outage duration × rule adherence, with a scattered-outage comparison at the same missing fraction and a no-outage control at each `p`.
- **A proposed variant, not a new algorithm.** Method 3 adds an auxiliary loss that trains the recurrent policy to predict occupancy in cells it cannot currently see.
- **A reproducible environment.** A Gymnasium warehouse with generated layouts, rule-following workers and scheduled outages, whose scenarios replay identically on every machine.
- **A valid result either way.** If the auxiliary method does not win, or the freeze heuristic does, that is reported as a finding.

## Main findings

On the held-out test set the motion-predicting planner succeeded in 86.96% of the 2,400 scenarios, ahead of four-frame PPO (80.11%), the best learned method, and of privileged A* (85.50%), which sees the workers but does not predict them. Neither recurrent policy improved on four frames of history, and the auxiliary prediction loss did not help: method 3 reached 60.54%. Its prediction head ranks hidden cells above chance but far below the planner's tracker (AUROC 0.69 against 0.80). The details are in the navigation results, the [learned-method methodology](methodology_learned.md), the [data-efficiency results](results_data_efficiency.md) and the [prediction-quality results](results_prediction.md).

# Problem formulation

The robot never sees the full state of the warehouse, so the task is a partially observable Markov decision process (POMDP), not an MDP:

$$
\mathcal{M} = (S,\ A,\ P,\ R,\ \Omega,\ O,\ \gamma)
$$

## States

A state `s_t` holds the static map, the robot's cell, the goal, every worker's cell and heading, the rule adherence `p`, the step `t` and the outage schedule. `p` is constant within an episode and varies across episodes. Worker headings, `p` and the outage schedule are never observed, and during an outage neither are the worker positions.

## Observations

An observation `o_t` has two parts, identical for every method:

- a full-map tensor of shape (6, H, W): blocked cells, robot, goal, and three mutually exclusive states for each free cell: seen empty, seen worker, not observed;
- three scalars: a valid flag (0 during an outage), the steps since the last valid reading divided by `T`, and the steps left divided by `T`.

Workers are visible only inside a 7×7 window centred on the robot, which shelves do not block. During an outage the whole window is "not observed". A missing reading is never encoded as an empty cell, and workers carry no identities, headings or velocities. `O(o | s')` is deterministic given the state and the schedule.

## Actions

`A = {N, S, E, W, wait}`. The robot moves one cell per step; moving into a shelf, a wall or off the map leaves it in place.

## Dynamics

The robot and the workers move simultaneously, each from its position at the start of the step. The robot's move is deterministic. Each worker moves one cell per step: in an aisle it always goes straight; at a decision point (an intersection, a corner or a dead end) it follows the rule *straight → right → left → back*, taking the first legal move, with probability `p`, and otherwise picks uniformly among the legal moves except back. Workers ignore the robot and may share a cell.

An episode ends in one of three absorbing outcomes:

- **collision:** the robot and a worker end the step in the same cell, or swap cells within the step (complete for speed 1); a collision on the step that reaches the goal still counts as a collision;
- **success:** the robot reaches the goal by step `T = 2L`, where `L` is the shortest-path length on the static map;
- **deadline:** `T` steps pass without reaching the goal.

## Rewards

Every step costs `0.5 / T`, the terminal step included; reaching the goal adds +1 and a collision adds −1. The undiscounted returns are therefore:

$$
G_{\text{success}}(k) = 1 - \frac{0.5\,k}{T}, \qquad G_{\text{collision}}(k) = -1 - \frac{0.5\,k}{T}, \qquad G_{\text{deadline}} = -0.5
$$

where `k` is the step on which the episode ends. Running out the full deadline costs at most 0.5, less than any collision, so success > deadline > collision.

## Discount and the ordering of outcomes

All learned methods use the same discount, γ = 0.99, which is not tuned: γ defines the objective the methods are compared on. The ordering of outcomes holds for every γ ∈ (0, 1]. With the reward of step `j` discounted by γ^(j−1), an episode that ends at step `k` satisfies

$$
G_{\text{success}} - G_{\text{deadline}} = \gamma^{k-1} + \frac{0.5}{T}\sum_{i=k}^{T-1}\gamma^{i} > 0
$$

$$
G_{\text{deadline}} - G_{\text{collision}} = \gamma^{k-1} - \frac{0.5}{T}\sum_{i=k}^{T-1}\gamma^{i} \;\ge\; \gamma^{k-1}\left(1 - 0.5\,\frac{T-k}{T}\right) > 0
$$

because the sum has `T − k < T` terms, each at most γ^(k−1). A policy can therefore never gain by colliding early instead of running out the clock, or by stalling instead of reaching the goal.

# Environment

The environment is a Gymnasium environment, `WarehouseEnv`, written for this project. Every episode is drawn from a pre-generated scenario, so all methods face exactly the same warehouses, workers and outages, and every scenario replays identically from its seed.

## Layouts

Each layout is a 15×15 grid including an outer wall. Shelf rows alternate with one-cell aisles; each shelf row is split into segments of 2–4 shelf cells by one-cell cross-aisles, and each segment is removed with probability 0.15 to open a few wider areas. Half of the layouts are transposed, so their main aisles run vertically. Every layout is checked to be connected, to have no dead ends and to have at least four intersections. A layout is a pure function of its id, so it is identical on every machine.

## Workers

Four workers move one cell per step under the turn rule above with rule adherence `p`. They start on distinct free cells at least three steps (Manhattan distance > 2) from the robot, so no episode begins with an unavoidable collision. Each scenario fixes the workers' own random generator; because workers ignore the robot, their trajectories are the same whatever the controller does.

## Outages

The sensor misses an expected fraction `f` = 0.4 of the readings in every outage condition; only how the missing readings are grouped changes. In the *scattered* pattern they are isolated single steps; in the *consecutive* pattern they come in blocks of exactly `d` steps, with at least one valid reading between blocks. The number of blocks, `f·T/d`, is rounded up with probability equal to its fractional part and down otherwise, so the expected missing fraction is exactly `f` for every `d`, and `d` is not confounded with `f`. The blocks are placed uniformly over all valid positions in the episode.

![Outage schedules at the same missing fraction](figures/outage_schedules.png)

*Figure 1. The same expected missing fraction, f = 0.4, spread as scattered single-step drops or as outages of 2, 4, 8 and 11 steps over a 40-step episode (red: sensor off). The realized fraction of each row differs from 0.4 because the number of blocks is rounded at random; d = 11 got one block in this draw.*

## What the robot sees

The robot sees the whole static map, its own cell and the goal, but workers only inside the 7×7 window around it, and nothing during an outage. The figure below shows one episode the step before an outage, with a worker in view, and the first step of the outage, when the window goes dark.

![One episode before and during an outage](figures/env_frames.png)

*Figure 2. A development scenario under last-seen A\*. Top: the step before an outage, with a worker inside the 7×7 window (left) and seen by the robot as a dark cell (right). Bottom: the first step of the outage; the window turns red and every cell becomes "not observed".*

## Scenarios and splits

A *base* is a layout, a start, a goal (at least 14 steps away on the static map, so `T ≥ 28`), the workers' initial cells and headings, and the worker seed. Each split uses its own layouts and seeds. Development, validation and test use a crossed design: every base is run under every `p` and every outage condition (none, scattered, and consecutive with each `d`), and a base keeps the same outages at every `p`, so the cells of the result heatmap are paired.

| Split | Layouts | Bases | Scenarios | Used for |
|---|---:|---:|---:|---|
| Train | 300 | 20,000 | 20,000 (one condition each) | Training the learned methods |
| Development | 30 | 30 | 720 | The calibration pilot only |
| Validation | 20 | 20 | 480 | Hyperparameter tuning and checkpoint selection |
| Test | 100 | 100 | 2,400 | Final results only |

In training, each scenario draws `p` uniformly from the grid, has no outage with probability 0.1 and otherwise one of the five outage conditions uniformly, so the no-outage control is not out of distribution. The scenario files are regenerated by a script and checked against SHA-256 hashes committed in the repository; they are byte-identical on NumPy 1.26 to 2.5.

## Final settings

The values below were locked on 6 December 2026 by the calibration pilot (Appendix A), using development scenarios only.

| Setting | Value | Reason |
|---|---|---|
| Grid | 15 × 15 including the wall | A collision-free path exists in every pilot scenario at 4 workers |
| Workers | 4, speed 1 | Solvable, with a 26-point gap between privileged A* and perfect foresight |
| Minimum start–goal distance | 14 (`T ≥ 28`) | Lets `d` reach 11 at `f` = 0.4 in the shortest episode |
| Missing fraction `f` | 0.4 (expected) | The widest feasible range of `d` |
| Outage lengths `d` | scattered, 2, 4, 8, 11 | Spread over the feasible range by spacing |
| Rule adherence `p` | 0.5, 0.7, 0.9, 1.0 | From frequent random turns to a fully followed rule |
| Discount γ | 0.99 | Fixed for all learned methods |
| Planner's assumed `p̂` | 0.758 | Maximum-likelihood fit on the 1.6 million worker moves of the training split |

# Appendix A. Calibration pilot

The pilot fixed the worker count and the outage settings before any method was trained or evaluated, using development scenarios and the three references only. Collisions turned out to be avoidable at every density tested, while the references failed mainly because they do not predict worker motion. That fixed 4 workers and an outage range spread by spacing, after both targets of the original rule were amended. It can be rerun with `python scripts/pilot.py` (about 2.5 minutes); its tables are in `docs/pilot/`.

## Design

Every setting ran on the same 200 development bases under all four values of `p`, 800 episodes per setting. Besides the references, a *perfect-foresight check* knows the workers' future moves (they ignore the robot, so a scenario fixes them) and searches over cells and time for any collision-free path to the goal. It is a diagnostic, not a method: it tells an unsolvable scenario apart from one that only prediction can solve.

## Worker density (no outages)

| Workers | Perfect foresight | Privileged A* | Last-seen A* |
|---:|---:|---:|---:|
| 2 | 100% | 91.8% | 91.5% |
| 3 | 100% | 81.5% | 81.9% |
| **4 (chosen)** | **100%** | **74.2%** | **74.1%** |
| 6 | 100% | 67.2% | 68.2% |
| 8 | 100% | 60.9% | 62.8% |
| 10 | 100% | 53.8% | 56.0% |
| 12 | 99.9% | 48.4% | 51.5% |

The original rule chose the highest density at which privileged A* succeeds about 90% of the time, which selects 2 workers. At 2 workers every reference is already near 92%, leaving little room for methods to differ, so the team amended the rule and chose 4: every scenario stays solvable, and privileged A* leaves a 26-point gap. Perfect foresight shows that this gap can be closed; it does not show which method closes it.

## Outage settings (4 workers, `f` = 0.4)

Last-seen A* barely reacts to outages: its success stays within 7 points of its no-outage level of 74% for every `f` and `d` tried. Without prediction, seeing the workers helps little, so last-seen A* cannot choose the outage range as the original rule intended. The range of `d` was therefore spread over what the shortest episode allows (up to 11 at `f` = 0.4) by spacing alone, without using any method's results. The freeze heuristic, by contrast, drops from 74% with no outages to 44% at `d` = 8, because waiting in place leaves it exposed to workers walking into it.

![Pilot results](../docs/pilot/pilot.png)

*Figure A1. Left: success with no outages against the number of workers; perfect foresight stays at 100% while both references fall. Right: success against outage length at 4 workers and f = 0.4 (0 = no outage, 1 = scattered; shaded: the chosen d values); last-seen A\* stays nearly flat while the freeze heuristic drops. 200 development bases × 4 values of p per point.*

## Rule adherence

At 4 workers, `p` changes the references' success by at most 4 points; at 12 workers the effect is clear (privileged A* 37.5% at `p` = 0.5, 58.5% at `p` = 1.0). The references do not use `p`, but it changes how the workers move. The grid {0.5, 0.7, 0.9, 1.0} was kept.
