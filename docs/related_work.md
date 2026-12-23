# Related work

Collected for the report's Discussion (TEAM-2). One entry per paper: the full reference, what the paper did, and how it relates to our question. Verify every detail against the paper before citing it in the report.

## POMDPs, warehouse robots and navigation among people (Nell)

1. **Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998).** Planning and acting in partially observable stochastic domains. *Artificial Intelligence*, 101(1–2), 99–134. https://doi.org/10.1016/S0004-3702(98)00023-X
   - Introduces POMDPs to AI planning: the agent acts on a belief over hidden states built from its history, and an exact offline algorithm solves small problems.
   - Our task is a POMDP in this sense (SPEC §2.9): during an outage the workers' positions are hidden, so a good policy must act on what it remembers. Exact belief-space planning does not scale to our state space, which is why we compare learned policies with and without memory, and a planner with an explicit belief over workers.

2. **Wurman, P. R., D'Andrea, R., & Mountz, M. (2008).** Coordinating hundreds of cooperative, autonomous vehicles in warehouses. *AI Magazine*, 29(1), 9–20. https://doi.org/10.1609/aimag.v29i1.2082
   - Describes the Kiva system, in which hundreds of robots carry shelving units through a warehouse grid to human pickers, coordinated centrally.
   - Motivates our setting of shelf rows and aisles (SPEC §2.1). Kiva robots work in a centrally coordinated zone with full knowledge of each other; we study the harder case of a single robot sharing aisles with people who do not coordinate with it, and whose positions it cannot always sense.

3. **Trautman, P., & Krause, A. (2010).** Unfreezing the robot: Navigation in dense, interacting crowds. In *2010 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)* (pp. 797–803). IEEE.
   - Names the "freezing robot problem": in dense crowds a planner that judges every path unsafe stops in place, although a feasible path usually exists; the authors argue that modelling how people react to the robot avoids this.
   - Our freeze heuristic is a deliberate version of this behaviour during outages, and our pilot (SPEC §9) found the same pattern: planners that do not predict collide often although a collision-free path almost always exists. Unlike their crowds, our workers ignore the robot, so predicting their independent motion is enough and interaction models are not needed.

## Learned methods (Zahi)

1. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).**
   - Introduces PPO, which reuses on-policy rollouts for several minibatch updates. Its clipped objective limits the incentive to make large changes to action probabilities.
   - Methods 1–3 share the clipped PPO learner so we can compare their memory and occupancy supervision (SPEC §3–4). In evaluation, they sample from the learned action distribution with a seed for each scenario (SPEC §5).

2. **Hausknecht, M., & Stone, P. (2015). Deep Recurrent Q-Learning for Partially Observable MDPs. In *Sequential Decision Making for Intelligent Agents: Papers from the AAAI 2015 Fall Symposium* (pp. 29–37). AAAI Press. [arXiv:1507.06527](https://arxiv.org/abs/1507.06527).**
   - DRQN uses an LSTM to integrate one frame at a time and compares it with a four-frame DQN on standard and flickering Atari games. Recurrence was a viable alternative to stacking, with advantages when observation quality changed.
   - Our methods 2 and 1 test the same memory choice with PPO under sensor outages (SPEC §3). Across five validation-selected seeds, the four-frame stack averaged 78.7% success versus 71.7% for recurrent PPO, whose results ranged from 62.2% to 81.6%.

3. **Ni, T., Eysenbach, B., & Salakhutdinov, R. (2022). Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs. In *Proceedings of the 39th International Conference on Machine Learning*, PMLR 162, 16691–16723. [PMLR](https://proceedings.mlr.press/v162/ni22a.html).**
   - Shows that recurrent model-free agents can compete with specialised POMDP methods when architecture and hyperparameters are chosen carefully.
   - This motivates recurrent PPO as our model-free memory baseline (SPEC §3). All five recurrent PPO seeds reached 60% validation success, but its mean learning-curve AUC was 0.468 versus 0.562 for PPO4 on this task (SPEC §6.1).

4. **Jaderberg, M., Mnih, V., Czarnecki, W. M., Schaul, T., Leibo, J. Z., Silver, D., & Kavukcuoglu, K. (2017). Reinforcement Learning with Unsupervised Auxiliary Tasks. In *5th International Conference on Learning Representations* (ICLR). [arXiv:1611.05397](https://arxiv.org/abs/1611.05397).**
   - UNREAL trains a shared representation with auxiliary tasks such as pixel control and reward prediction, giving the agent learning signals beyond the main task reward.
   - Method 3 uses a masked occupancy loss to train the shared encoder and LSTM (SPEC §4). Its selected checkpoints averaged 59.9% validation success versus 71.7% for method 2, and on the shared replays its head reached AUROC 0.688 versus 0.796 for the planner's tracker (SPEC §6.2 and [prediction results](../report/results_prediction.md)). Its weaker tuning winner and slower early curriculum progression may also have contributed to the navigation gap ([methodology](../report/methodology_learned.md)).

5. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). ACM. [DOI: 10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701).**
   - Introduces a framework that defines hyperparameter spaces as trials run and supports configurable search and early stopping.
   - We use Optuna's tree-structured Parzen estimator (TPE) sampler with pruning disabled. Each method had 16 trials of 999,424 steps, ranked by mean return on the same validation subset (SPEC §5 and §10).

6. **Huang, S., Dossa, R. F. J., Ye, C., Braga, J., Chakraborty, D., Mehta, K., & Araújo, J. G. M. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. *Journal of Machine Learning Research*, 23(274), 1–18. [JMLR](https://www.jmlr.org/papers/v23/21-1342.html).**
   - Presents a library of self-contained and benchmarked implementations, with each algorithm variant in its own file.
   - Our trainers adapt CleanRL's PPO and recurrent PPO implementations to warehouse observations (SPEC §5). We reuse its PPO update and recurrent rollout and sequence minibatching, and credit the source files in the trainer headers.

7. **Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum Learning. In *Proceedings of the 26th Annual International Conference on Machine Learning* (pp. 41–48). ACM. [DOI: 10.1145/1553374.1553380](https://doi.org/10.1145/1553374.1553380).**
   - Formalises training on easier examples first and shows how the order can improve learning and generalisation in vision and language tasks.
   - Our shared curriculum starts with short no-outage goals and expands to the full training mixture (SPEC §5). Without it, the policies in our no-outage pilots reached at most 1 of 80 validation goals. With it, PPO4 reached 48 and recurrent PPO reached 50 on those cases.

## Planning and evaluation (Mohammed)

1. **Phillips, M., & Likhachev, M. (2011).** [SIPP: Safe interval path planning for dynamic environments](https://doi.org/10.1109/ICRA.2011.5980306). In *2011 IEEE International Conference on Robotics and Automation* (pp. 5628–5635). IEEE.
   - SIPP groups consecutive collision-free times at a location into safe intervals. Our robot has uncertain worker positions during outages, so it searches over individual arrival times and assigns costs to predicted occupancy. Waiting can reduce that cost if a worker is likely to pass.

2. **Gordon, N. J., Salmond, D. J., & Smith, A. F. M. (1993).** [Novel approach to nonlinear/non-Gaussian Bayesian state estimation](https://doi.org/10.1049/ip-f-2.1993.0015). *IEE Proceedings F – Radar and Signal Processing, 140*(2), 107–113.
   - The bootstrap filter represents a hidden state with samples that evolve under a motion model and are reweighted using observations. Our particles represent all four workers jointly, so the tracker can retain several explanations of an anonymous detection and propagate them while the sensor is off.

3. **Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. G. (2021).** [Deep reinforcement learning at the edge of the statistical precipice](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). *Advances in Neural Information Processing Systems, 34*, 29304–29320.
   - The authors show how few training runs can make rankings based on point estimates unreliable and recommend reporting uncertainty. We show the five seed values alongside bootstrap intervals and preserve shared scenario draws across controllers. Additional test episodes cannot replace independent training runs.
