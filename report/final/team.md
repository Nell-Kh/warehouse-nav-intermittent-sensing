
# Reproducibility and team contributions

Code, scenarios, checkpoints (release `models-v1`) and commands: https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing. A fresh clone reproduced all 19 test runs exactly.

- **Nell Khoury** (simulator and references): environment, layouts, scenarios, the three references, calibration pilot, p̂, prediction quality, rendering and demo video; sections 1–3, 6 and 7; report assembly.
- **Zahi Haddad** (learned methods): PPO core, methods 1–3, auxiliary target, curriculum, Optuna tuning, the fifteen main runs, learning curves and data efficiency.
- **Mohammed Badran** (planner and evaluation): controller interface, episode runner, results format, the motion-predicting planner, navigation metrics, statistics, main figures and the final test evaluation.
