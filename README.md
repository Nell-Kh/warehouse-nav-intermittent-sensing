# Warehouse Navigation under Intermittent Sensing

Reinforcement Learning course project, University of Haifa.

**Research question:** under intermittent sensing, when does predictive memory improve warehouse navigation beyond short observation histories and explicit motion-based planning?

A robot navigates a grid warehouse among workers who follow a turn rule with probability `p` (rule adherence). Its 7×7 sensor drops out, in single steps or in outages of duration `d`. We compare PPO with a 4-frame history, recurrent PPO, recurrent PPO with an auxiliary occupancy-prediction loss, and a motion-predicting planner, across `d × p`.

Full design: [docs/SPEC.md](docs/SPEC.md) · Progress: [docs/PLAN.md](docs/PLAN.md) · Team rules: [CONTRIBUTING.md](CONTRIBUTING.md)

## Status

Complete. The final report is [report/final_report.pdf](report/final_report.pdf), and each section's source is in [report/](report/).

On 2,400 held-out test scenarios, the motion-predicting planner succeeded in 86.96% of episodes, ahead of privileged A\* (85.50%) and last-seen A\* (80.63%). The best learned policy, PPO with four frames, reached 80.11% (mean of five seeds), recurrent PPO 70.48% and recurrent PPO with the auxiliary occupancy loss 60.54%. Full tables: [report/results_navigation.md](report/results_navigation.md).

The 10-minute presentation from December 25, 2026: [slides](docs/presentation/slides.pdf) and the [demo video](docs/presentation/demo_method1_vs_method3.mp4). In the video, on the same test scenario with 11-step outages, PPO with four frames reaches the goal and recurrent PPO with the auxiliary loss collides with a worker it never saw. `python scripts/make_demo_video.py` regenerates it once the [trained models](#trained-models) are set up.

## Setup

Requires Python 3.10 or newer.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Generate the scenarios

The four data splits are generated, not committed. About 30 seconds:

```
python scripts/generate_scenarios.py --check
```

This writes `scenarios/{train,dev,val,test}.jsonl` and fails if a file differs from the hashes in `configs/scenario_hashes.json`. Load a split with `whnav.env.scenarios.load_scenarios("train", hashes="configs/scenario_hashes.json")`.

## Trained models

[Download the 15 selected checkpoints](https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing/releases/download/models-v1/checkpoints_selected.zip) for PPO4, RPPO and RPPO Aux across five training seeds each.

From the repository root, extract the ZIP and verify the SHA-256 hashes.

```sh
unzip -n /path/to/checkpoints_selected.zip
python scripts/checkpoint_manifest.py verify
```

The archive contains the weights in `checkpoints/selected/` and a copy of `configs/checkpoints_manifest.json`. The `-n` option preserves the manifest from Git so the verification checks the weights against the repository's hashes.

To regenerate the data-efficiency figure, tables and report, [download `results_learned.zip`](https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing/releases/download/models-v1/results_learned.zip), unzip it at the repository root, and run `python scripts/learning_curves.py --report report/results_data_efficiency.md`.

## Reproduce the results

Generate the locked scenarios and check their SHA-256 hashes.

```sh
python scripts/generate_scenarios.py --check
```

Set up and verify the 15 validation-selected checkpoints as described in [Trained models](#trained-models). The evaluator checks each `file_name` in `checkpoints/selected/` against its SHA-256 hash and requires seeds 1–5 for each of `ppo4`, `rppo` and `rppo_aux`. It ignores the validation-only fields `score` and `val_score`.

```sh
python scripts/evaluate.py --split test --n-jobs 4
python scripts/make_figures.py --split test
```

The evaluator checks the scenario hash and writes 19 CSVs with 45,600 episode rows in `results/test/`. Each learned-policy worker uses one Torch CPU thread. With four workers, evaluation took about 3 minutes 36 seconds on our CPU and the seven figures (PDF and PNG) and four summary tables took another 7 seconds. Times vary by machine.

To check one [reported test result](report/results_navigation.md) directly from the newly generated episodes, run the following command. It should print `2087/2400 (86.96%)` for the motion planner.

```sh
python - <<'PY'
import csv

with open("results/test/planner_seed-1.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
wins = sum(row["outcome"] == "success" for row in rows)
print(f"{wins}/{len(rows)} ({wins / len(rows):.2%})")
PY
```

The complete outcome table is in [navigation_overall.csv](report/figures/navigation_overall.csv). Run the check above for TEAM-5 on a fresh clone, using the newly generated files in `results/test/`.

For a validation dry run with the three reference controllers and the motion planner, use a separate output root.

```sh
python scripts/generate_scenarios.py --splits val --check
python scripts/evaluate.py --split val --references-only --n-jobs 4 --results results/dry-run
python scripts/make_figures.py --split val --results results/dry-run --out results/dry-run/figures
```

The four-controller validation evaluation took about 2 seconds with four workers in our dry run. The scenario check and figure exports take a few more seconds. It produced 1,920 rows, including 426 planner successes out of 480 scenarios. To include early learned checkpoints in a validation dry run, supply their manifest with `--manifest` in place of `--references-only` and use a separate `--results` root.

## Run the tests

```
pytest -q
```

## Build the report

The final report joins the section files in `report/` and needs [pandoc](https://pandoc.org) and XeLaTeX.

```
python report/final/build.py
```

This writes `report/final_report.pdf`.

## Repository layout

```
src/whnav/
  env/        grid, workers, sensor outages, scenarios
  planners/   last-seen A*, privileged A*, freeze heuristic, motion-predicting planner
  agents/     PPO 4-frame, recurrent PPO, recurrent PPO + auxiliary loss
  eval/       metrics, statistics, plots
scripts/      scenario generation, training, tuning, evaluation, figures
configs/      experiment and hyperparameter settings
tests/        unit and replay tests
docs/         spec, plan, related work, calibration pilot, presentation
report/       report sections, figures and result tables
  final/      builds report/final_report.pdf from the sections
```

Three scripts in `scripts/` are development pilots and aren't needed to reproduce the results: `train_method1.py` trains PPO4 or recurrent PPO on no-outage scenarios and compares them with privileged A\*, `train_stage0_nooutage.py` is the curriculum pilot behind the 48 of 80 no-outage goals, and `benchmark_training.py` measured CPU training throughput for the training budget (RL-3).

## Team

| Name | GitHub | Role |
|---|---|---|
| Nell Khoury | [@Nell-Kh](https://github.com/Nell-Kh) | Simulator and references |
| Zahi Haddad | [@zahi-haddad](https://github.com/zahi-haddad) | Learned methods |
| Mohammed Badran | [@mwbadran](https://github.com/mwbadran) | Planner and evaluation |
