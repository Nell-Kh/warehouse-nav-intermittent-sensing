# Methodology for the learned methods

## Algorithm and comparison

The navigation problem is partially observable even when the sensor works. The robot knows the map and goal, but it sees anonymous workers only in a 7×7 window. During an outage, the current observation contains no worker detections. Previous readings can help infer where workers may have moved, so we compare a short fixed observation history, a recurrent history, and a recurrent history trained with additional occupancy supervision.

All three policies use proximal policy optimization (PPO) with a categorical actor over the four moves and wait, and a critic that estimates state value. PPO learns from rollouts of its current policy and uses a clipped likelihood-ratio objective to reuse a rollout across multiple minibatch passes. Our implementation adapts CleanRL's feed-forward PPO and the rollout and sequence-minibatch mechanics of its recurrent PPO. [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347) · [Huang et al. (2022)](https://www.jmlr.org/papers/v23/21-1342.html)

A recurrent value-based agent such as DRQN could also integrate observations over time. Using PPO for all three policies keeps the policy objective, generalized advantage estimation, entropy bonus and value loss common to the comparison. Recurrent model-free RL has also been shown to provide a competitive baseline across many partially observable tasks, with performance sensitive to architecture and training choices. [Hausknecht and Stone (2015)](https://arxiv.org/abs/1507.06527) · [Ni et al. (2022)](https://proceedings.mlr.press/v162/ni22a.html)

## Observations and network

Each step supplies a six-channel map and three normalized scalars. The map encodes blocked cells, robot and goal positions, and three worker-observation states (seen empty, seen occupied, and unobserved). The scalars record whether the current reading is valid, time since a valid reading, and time remaining. All learned policies receive these observations. Previous actions, worker identities and simulator worker positions are excluded from the policy inputs. The actor samples from its categorical distribution at validation time, using a dedicated generator seeded from the training seed and scenario ID.

The spatial encoder uses three 3×3 convolutions with 32, 64 and 64 output channels, respectively. The third layer uses stride 2. The convolutional features are flattened, concatenated with the scalars, and projected through a ReLU layer. Each method shares its resulting features between its actor and critic.

```mermaid
flowchart LR
    A["Latest observation"] --> B["Four-frame stack"]
    A --> C["Single frame"]
    B --> D["Convolutional encoder"]
    C --> E["Convolutional encoder"]
    D --> F["Method 1 actor and critic"]
    E --> L["LSTM"]
    L --> G["Methods 2 and 3 actor and critic"]
    L --> H["Method 3 occupancy logits, 9 × 9"]
```

**Method 1, PPO with four frames.** We concatenate the latest four maps along the channel axis and concatenate the corresponding scalar vectors in the same oldest-to-newest order. The network receives a 24×15×15 map tensor and a 12-component vector. At the first step, all four slots contain the initial observation. Each subsequent step appends one frame and drops the oldest. The network has direct access to recent detections within the four-frame window, which can fall entirely inside a longer outage.

**Method 2, recurrent PPO.** The observation encoder yields a 256-component vector at each step and an LSTM updates both hidden and cell state. Both states start at zero at episode boundaries. Rollouts save the LSTM state at their start. PPO shuffles the environment columns for minibatching and preserves the temporal order within each column. Episode-start flags clear the corresponding state across same-step resets in the vectorized environment.

## Occupancy supervision

Method 3 adds a linear prediction head to the LSTM features of method 2. Its 81 logits represent a 9×9 patch centered on the current robot position. The target is current occupancy in unobserved traversable cells. When a reading is valid, the mask includes eligible cells outside the 7×7 window. During an outage, it includes every eligible cell in the patch. Off-map cells, blocked cells and the robot's own cell are always excluded. The simulator supplies labels for the same time step as the policy observation. During replay, the sigmoid of each logit gives an occupancy score, and off-map entries are represented as NaN. Auxiliary supervision on shared features is motivated by work on learning representations from signals beyond the task reward. [Jaderberg et al. (2017)](https://arxiv.org/abs/1611.05397)

The optimization loss is $L_{\mathrm{policy}}-c_e H+c_v L_{\mathrm{value}}+\lambda L_{\mathrm{occupancy}}$. The last term is binary cross-entropy with logits on masked cells, with zero contribution when the mask is empty. A sample of 1,000 distinct training scenarios replayed with the freeze heuristic contained 15,218 positive cells and 576,764 negative cells. Their ratio gives the positive-class multiplier of 37.900118. We fit the loss weight $\lambda$ on validation.

The $\lambda=0$ ablation uses the same shared architecture, initialization seed, scenario order and minibatch random stream as method 2. The auxiliary head draws from a separate seeded stream after shared initialization. A CPU test verified exactly equal starting values for the shared parameters and agreement within an absolute tolerance of $10^{-6}$ after two PPO updates. This equivalence compares matched configurations.

## Training curriculum

All three methods use the same training curriculum. Each early episode keeps the layout, start, worker states, adherence value and worker seed of a version-2 no-outage training scenario. Its goal is sampled from free cells at exactly the current shortest-path distance, excluding worker starting cells. The usual deadline remains twice that distance. Training starts at distance 2 and advances by 2 whenever the policy succeeds in at least 60% of its last 200 episodes at the current distance. If a distance stalls for 500,000 environment steps, the mastery threshold drops to 40% once.

At distance 14, the sampler begins drawing original training scenarios, with the shortest paths available first. It then expands the eligible set until the whole training mixture is available at 40% of the run. This cutoff applies regardless of the distance reached. A no-outage pilot reached 48 successes on 80 held-out versions of the task at 2,750,464 steps with four-frame PPO. Privileged A* reached 56 on the same episodes. The pilot used held-out scenarios for evaluation and training scenarios for every curriculum episode.

## Tuning and final training

Each method has a seeded Optuna TPE study with 16 trials and 999,424 environment steps per trial, using training seed 100. Each trial runs its full budget. The objective is mean validation return at the end of training, with the success rate recorded alongside it. Every trial uses the same 288 validation scenarios, drawn from 12 bases crossed with all four adherence values and the six sensing conditions. [Akiba et al. (2019)](https://arxiv.org/abs/1907.10902)

| Hyperparameter | Search space |
| --- | --- |
| Learning rate | Log-uniform from $10^{-4}$ to $10^{-3}$ |
| Entropy coefficient | Log-uniform from 0.001 to 0.05 |
| PPO clip coefficient | Uniform from 0.1 to 0.3 |
| GAE parameter | Uniform from 0.90 to 0.99 |
| PPO update epochs | 2, 4, or 8 |
| Minibatches | 2 or 4 |
| Hidden width | 128 or 256 |
| Occupancy loss weight, method 3 | Log-uniform from 0.05 to 2.0 |
| Discount factor | Fixed at 0.99 |

Hidden width controls the encoder output for method 1 and the LSTM state for methods 2 and 3. The final protocol uses seeds 1 through 5 at 5,998,592 environment steps per method and seed. The trainers use 16 parallel environments and 128 transitions per rollout. After the curriculum, each run samples the complete 20,000-scenario v2 training mixture, with scattered outages, consecutive outages of 2, 4, 8 or 11 steps, and a 10% no-outage sampling share. The expected missing fraction in outage conditions is 0.4. Tuned settings are held fixed across the five runs of each method.

We evaluate every 51,200 environment steps. Per run, the checkpoint with the highest mean validation return is selected, breaking ties by higher success rate and then earlier environmental step. Each selected checkpoint has a recorded SHA-256 hash. This keeps the choice tied to the fixed validation cases while reserving the test split for final evaluation.

The [validation learning-curve analysis](results_data_efficiency.md) uses 60% success as its primary crossing threshold because at least one seed of each method reached it. The 80% crossing remains a secondary benchmark. Both thresholds summarize learning speed after training and leave the tuning objective and checkpoint selection rule unchanged.

All experiments use PyTorch on the CPU of one Apple M5 MacBook Air with four performance cores, six efficiency cores and 24 GB RAM. Single-process timing runs of 50,000 environment steps gave approximately 500 steps/s for four-frame PPO and 366 steps/s for recurrent PPO. The experiment logs record wall time for each training seed.

| Method | LR | Entropy coefficient | Clip | GAE parameter | Epochs | Minibatches | Hidden width | Aux weight | Winning mean validation return | Winning success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ppo4 | 0.0009818 | 0.004232 | 0.18882 | 0.9643 | 4 | 4 | 128 | — | -0.1521 | 51.0% |
| rppo | 0.00091535 | 0.0039338 | 0.19454 | 0.92565 | 4 | 4 | 128 | — | -0.2237 | 44.8% |
| rppo_aux | 0.00022874 | 0.012888 | 0.26921 | 0.96105 | 4 | 4 | 256 | 0.094455 | -0.5126 | 24.7% |

At 999,424 environment steps, the winning method 3 configuration achieved 24.7% validation success, compared with 51.0% for PPO4 and 44.8% for RPPO. In the first 12 trials per method, nine method 3 trials were still at curriculum distance $k=2$ when the full training mixture began, compared with four RPPO trials, suggesting that the short tuning budget favors methods that learn quickly early on. The tuning budget may therefore have contributed to method 3's lower final performance, and these runs cannot isolate the effect of the auxiliary loss.

| Method | Final-run wall time per seed | Mean |
| --- | ---: | ---: |
| ppo4 | 236.5–309.7 min | 286.7 min |
| rppo | 232.7–302.7 min | 279.8 min |
| rppo_aux | 243.2–316.6 min | 290.7 min |
