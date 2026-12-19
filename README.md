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
