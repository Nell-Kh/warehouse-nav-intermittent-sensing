# Warehouse Navigation under Intermittent Sensing

Reinforcement Learning course project, University of Haifa.

**Research question:** under intermittent sensing, when does predictive memory improve warehouse navigation beyond short observation histories and explicit motion-based planning?

A robot navigates a grid warehouse among workers who follow a turn rule with probability `p` (rule adherence). Its 7×7 sensor drops out, in single steps or in outages of duration `d`. We compare PPO with a 4-frame history, recurrent PPO, recurrent PPO with an auxiliary occupancy-prediction loss, and a motion-predicting planner, across `d × p`.

Full design: [docs/SPEC.md](docs/SPEC.md) · Progress: [docs/PLAN.md](docs/PLAN.md) · Team rules: [CONTRIBUTING.md](CONTRIBUTING.md)

## Status

Working on `main`: the Gymnasium environment with generated layouts and pre-generated scenario splits (`whnav.env`), the PPO core and the auxiliary occupancy target (`whnav.agents`), the episode runner and results files (`whnav.eval`), and the A\* references and freeze heuristic (`whnav.planners`). The calibration pilot has locked the experiment's settings ([SPEC §9–10](docs/SPEC.md#9-calibration-pilot-env-7), `docs/pilot/`). Next: method 1, the planner's tracker and training on the final scenarios. Timeline: [SPEC §8](docs/SPEC.md#8-timeline).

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
unzip /path/to/checkpoints_selected.zip
python scripts/checkpoint_manifest.py verify
```

The archive contains the weights in `checkpoints/selected/` and the manifest at `configs/checkpoints_manifest.json`.

To regenerate the data-efficiency figure, tables and report, [download `results_learned.zip`](https://github.com/Nell-Kh/warehouse-nav-intermittent-sensing/releases/download/models-v1/results_learned.zip), unzip it at the repository root, and run `python scripts/learning_curves.py --report report/results_data_efficiency.md`.

## Reproduce the results

Generate the locked scenarios and check their SHA-256 hashes.

```sh
python scripts/generate_scenarios.py --check
```

Set up the 15 validation-selected checkpoints as described in [Trained models](#trained-models). The manifest's `checkpoints` list has one entry for each combination of `ppo4`, `rppo`, and `rppo_aux` with training seeds 1–5. Each entry uses `method`, `seed`, `selected_step`, `val_score`, `file_name` (such as `ppo4_seed1_step100000.pt`), and `sha256`. The top-level `score` identifies the validation metric used for selection. Evaluation checks the hashes in `checkpoints/selected/` before running the RL-5 checkpoint loader.

```sh
python scripts/evaluate.py --split test --n-jobs 4
python scripts/make_figures.py --split test
```

The evaluator checks the scenario hash and writes one CSV per run in `results/test/`. The locked test split should yield 19 CSVs and 45,600 episode rows. Each learned-policy worker uses one Torch CPU thread, and `--n-jobs` controls the number of concurrent scenario workers. The figure script reads those CSVs and writes the navigation PDFs, PNGs, and tables into `report/figures/`. The evaluator prints the elapsed time. Full evaluation time depends on the checkpoints and the number of CPU workers.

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

## Repository layout

```
src/whnav/
  env/        grid, workers, sensor outages, scenarios
  planners/   last-seen A*, privileged A*, freeze heuristic, motion-predicting planner
  agents/     PPO 4-frame, recurrent PPO, recurrent PPO + auxiliary loss
  eval/       metrics, statistics, plots
configs/      experiment and hyperparameter settings
tests/        unit and replay tests
docs/         spec and plan
```

## Team

| Name | GitHub | Role |
|---|---|---|
| Nell Khoury | [@Nell-Kh](https://github.com/Nell-Kh) | Simulator and references |
| Zahi Haddad | [@zahi-haddad](https://github.com/zahi-haddad) | Learned methods |
| Mohammed Badran | [@mwbadran](https://github.com/mwbadran) | Planner and evaluation |
