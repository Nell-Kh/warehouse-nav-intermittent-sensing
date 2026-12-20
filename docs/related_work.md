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

PPO, recurrent RL under partial observability, auxiliary losses, tuning.

## Planning and evaluation (Mohammed)

1. **Phillips, M., & Likhachev, M. (2011).** [SIPP: Safe interval path planning for dynamic environments](https://doi.org/10.1109/ICRA.2011.5980306). In *2011 IEEE International Conference on Robotics and Automation* (pp. 5628–5635). IEEE.
   - SIPP groups consecutive collision-free times at a location into safe intervals. Our robot has uncertain worker positions during outages, so it searches over individual arrival times and assigns costs to predicted occupancy. Waiting can reduce that cost if a worker is likely to pass.

2. **Gordon, N. J., Salmond, D. J., & Smith, A. F. M. (1993).** [Novel approach to nonlinear/non-Gaussian Bayesian state estimation](https://doi.org/10.1049/ip-f-2.1993.0015). *IEE Proceedings F – Radar and Signal Processing, 140*(2), 107–113.
   - The bootstrap filter represents a hidden state with samples that evolve under a motion model and are reweighted using observations. Our particles represent all four workers jointly, so the tracker can retain several explanations of an anonymous detection and propagate them while the sensor is off.

3. **Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. G. (2021).** [Deep reinforcement learning at the edge of the statistical precipice](https://papers.nips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). *Advances in Neural Information Processing Systems, 34*, 29304–29320.
   - The authors show how few training runs can make rankings based on point estimates unreliable and recommend reporting uncertainty. We show the five seed values alongside bootstrap intervals and preserve shared scenario draws across controllers. Additional test episodes cannot replace independent training runs.
