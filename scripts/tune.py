"""Run or resume one equal-budget validation-only Optuna study."""

from __future__ import annotations

import argparse
import fcntl
import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from whnav.agents.config import PPOConfig
from whnav.agents.experiments import METHODS, CurriculumLog, fit, load_method_config
from whnav.agents.policy_controller import PolicyController
from whnav.agents.validation import (
    ValidationSettings,
    curve_row,
    load_validation_settings,
    validation_subset,
)
from whnav.env.scenario import Scenario
from whnav.env.scenarios import load_scenarios, sha256_file
from whnav.eval.results import LearningCurveRow
from whnav.eval.runner import evaluate

if TYPE_CHECKING:
    from optuna.trial import Trial


def search_parameters(trial: Trial, space: dict[str, dict]) -> dict[str, int | float]:
    """Draw categorical and continuous values from the declared space."""
    values = {}
    for name, rule in space.items():
        if "choices" in rule:
            values[name] = trial.suggest_categorical(name, rule["choices"])
        else:
            low, high = rule["range"]
            values[name] = trial.suggest_float(name, low, high, log=rule.get("log", False))
    return values


def score_configuration(
    method: str,
    config: PPOConfig,
    training: Sequence[Scenario],
    validation: Sequence[Scenario],
    settings: ValidationSettings,
    curriculum_log: Path,
) -> LearningCurveRow:
    """Train and score one configuration, independent of the study coordinator."""
    start = perf_counter()
    log = nullcontext()
    if config.curriculum:
        curriculum_log.parent.mkdir(parents=True, exist_ok=True)
        log = curriculum_log.open("w", newline="", encoding="utf-8")
    with log as stream:
        result = fit(config, training, on_update=CurriculumLog(stream) if stream else None)
    episodes = evaluate(
        partial(PolicyController, result.agent, k=config.frame_stack, method=method),
        validation,
        method=method,
        train_seed=config.seed,
        n_jobs=settings.n_jobs,
    )
    return curve_row(
        episodes,
        method=method,
        seed=config.seed,
        step=result.env_steps,
        elapsed=perf_counter() - start,
    )


def evaluate_candidate(method: str, candidate_path: Path, validation_path: Path) -> None:
    """Evaluate a reserved trial with an independently restartable result file."""
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    config = load_method_config(method, candidate_path.with_name("config.json"))
    settings = load_validation_settings(validation_path)
    torch.set_num_threads(settings.torch_threads)
    result_path = candidate_path.with_name("result.json")
    with result_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result_path.exists():
            return
        hashes = "configs/scenario_hashes.json"
        training = load_scenarios("train", "scenarios", hashes=hashes)
        val = validation_subset(load_scenarios("val", "scenarios", hashes=hashes), settings.n_bases)
        if candidate["steps"] != config.total_timesteps:
            raise ValueError("reserved trial step count differs from its configuration")
        row = score_configuration(
            method, config, training, val, settings, candidate_path.with_name("curriculum.csv")
        )
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(row), indent=2) + "\n", encoding="utf-8")
        temporary.replace(result_path)


def main() -> None:
    """Keep completed trials in SQLite and restart interrupted trials."""
    import optuna

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--space", type=Path, default=Path("configs/search_space.json"))
    parser.add_argument("--validation", type=Path, default=Path("configs/validation.json"))
    parser.add_argument("--storage-dir", type=Path, default=Path("optuna/stage0-deadline"))
    parser.add_argument("--config-out", type=Path, default=Path("configs"))
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.candidate is not None:
        evaluate_candidate(args.method, args.candidate, args.validation)
        return
    method = args.method
    settings = load_validation_settings(args.validation)
    torch.set_num_threads(settings.torch_threads)
    protocol = json.loads(args.space.read_text(encoding="utf-8"))
    base = load_method_config(method)
    hashes = "configs/scenario_hashes.json"
    training = load_scenarios("train", "scenarios", hashes=hashes)
    val = validation_subset(load_scenarios("val", "scenarios", hashes=hashes), settings.n_bases)
    search = protocol["common"] | protocol.get(method, {})
    training_settings = protocol.get("training", {})
    trial_config = replace(
        base,
        **training_settings,
        total_timesteps=protocol["steps_per_trial"],
        seed=protocol["training_seed"],
    )

    def objective(trial: Trial) -> float:
        """Fit one trial and score it by held-out mean episode return."""
        config = replace(trial_config, **search_parameters(trial, search))
        row = score_configuration(
            method,
            config,
            training,
            val,
            settings,
            args.storage_dir / "curriculum" / f"{method}_trial{trial.number}.csv",
        )
        trial.set_user_attr("success_rate", row.success_rate)
        trial.set_user_attr("collision_rate", row.collision_rate)
        trial.set_user_attr("deadline_rate", row.deadline_rate)
        trial.set_user_attr("n_episodes", row.n_episodes)
        trial.set_user_attr("wall_clock_s", row.wall_clock_s)
        trial.set_user_attr("env_steps", row.env_steps)
        return row.mean_return

    args.storage_dir.mkdir(parents=True, exist_ok=True)
    database = args.storage_dir / f"{method}.db"
    # Different methods can run in parallel. A process lock distinguishes stale
    # RUNNING trials from active work and preserves the quota on restarts.
    with (args.storage_dir / f"{method}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        study = optuna.create_study(
            study_name=method,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=protocol["sampler_seed"]),
            pruner=optuna.pruners.NopPruner(),
            storage=f"sqlite:///{database}",
            load_if_exists=True,
        )
        signature = {
            "training_config": asdict(trial_config),
            "scenario_hashes_sha256": sha256_file(hashes),
            "search": search,
            "validation_ids": [scenario.scenario_id for scenario in val],
        }
        previous = study.user_attrs.get("protocol", signature)
        if previous != signature:
            parser.error("existing study used a different training or validation protocol")
        study.set_user_attr("protocol", signature)
        for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        remaining = max(0, protocol["n_trials"] - len(completed))
        if remaining:
            study.optimize(objective, n_trials=remaining)
        study.trials_dataframe().to_csv(args.storage_dir / f"{method}_trials.csv", index=False)
        best = replace(
            base,
            **(training_settings | study.best_params),
            total_timesteps=protocol["steps_per_run"],
        )
        args.config_out.mkdir(parents=True, exist_ok=True)
        path = args.config_out / f"{method}_best.json"
        path.write_text(json.dumps(asdict(best), indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "method": method,
                    "best_trial": study.best_trial.number,
                    "mean_val_return": study.best_value,
                    "val_success_rate": study.best_trial.user_attrs["success_rate"],
                    "config": asdict(best),
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
