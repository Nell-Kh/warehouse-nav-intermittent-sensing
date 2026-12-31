---
title: "When the Sensor Goes Dark: Warehouse Navigation under Intermittent Sensing"
subtitle: "Reinforcement Learning — Final Project Report"
author:
  - "Nell Khoury · Zahi Haddad · Mohammed Badran"
  - "Course lecturer: Prof. Teddy Lazebnik · University of Haifa"
date: "December 2026"
abstract: |
  A warehouse robot sees workers in a 7×7 window, with outages of up to eleven steps. We ask when predictive memory improves navigation in this POMDP. We compare three PPO agents with different memory (four stacked frames, an LSTM, and an LSTM trained with an auxiliary occupancy-prediction loss) against a particle-filter planner with time-expanded A\*, on 2,400 held-out scenarios varying outage length and worker predictability. The planner succeeded in 86.96% of scenarios versus 80.11% for four-frame PPO, the best learned policy. Its overall lead over privileged A\* (85.50%) was inconclusive. Of the 35 extra successes, 33 came with uninterrupted sensing. Neither recurrent policy beat four frames at this budget. Occupancy AUROC was 0.69 for the auxiliary head and 0.80 for the tracker. Code and checkpoints: https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing
---

