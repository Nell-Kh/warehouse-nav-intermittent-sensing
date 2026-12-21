---
title: "When the Sensor Goes Dark: Warehouse Navigation under Intermittent Sensing"
subtitle: "Reinforcement Learning — Final Project Report"
author:
  - "Nell Khoury · Zahi Haddad · Mohammed Badran"
  - "Course lecturer: Prof. Teddy Lazebnik · University of Haifa"
date: "December 2026"
abstract: |
  A warehouse robot shares its aisles with workers it sees only in a 7×7 window, and its sensor drops out for up to eleven steps. We ask when predictive memory improves navigation in this POMDP. We compare three PPO agents with different memory (four stacked frames, an LSTM, and an LSTM trained with an auxiliary occupancy-prediction loss) against a particle-filter planner with time-expanded A\*, on 2,400 held-out scenarios varying outage length and worker predictability. The planner succeeded in 86.96% of scenarios, ahead of privileged A\* that sees every worker (85.50%) and the best learned policy, four-frame PPO (80.11%). Its advantage shrank with long outages and disappeared when workers turned at random half the time. Neither recurrent policy improved on four frames at our training budget, and the auxiliary head's occupancy predictions stayed weak (AUROC 0.69 against the tracker's 0.80). Code and checkpoints: https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing
---

