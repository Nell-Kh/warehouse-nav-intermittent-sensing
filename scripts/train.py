"""Run one of the 15 learned-method experiments on the version-2 training mixture."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import torch

from whnav.agents.experiments import METHODS, CurriculumLog, fit, load_method_config
from whnav.agents.validation import ValidationRecorder, load_validation_settings
from whnav.env.scenarios import load_scenarios, sha256_file

SEEDS = tuple(range(1, 6))


def main() -> None:
    """Train from the chosen seed and mark completion after the last validation."""
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=Path("configs/validation.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    settings = load_validation_settings(args.validation)
    torch.set_num_threads(settings.torch_threads)
    config = replace(load_method_config(args.method, args.config), seed=args.seed)
    hashes = "configs/scenario_hashes.json"
    training = load_scenarios("train", "scenarios", hashes=hashes)
    validation = load_scenarios("val", "scenarios", hashes=hashes)
    recorder = ValidationRecorder(
        config,
        args.method,
        validation,
        settings,
        results_dir=args.results_dir,
        checkpoints_dir=args.checkpoints_dir,
    )
    runs_dir = args.results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary = runs_dir / f"{args.method}_seed{args.seed}.json"
    config_hash = sha256_file(args.config)
    scenario_hash = sha256_file(hashes)
    with summary.with_suffix(".lock").open("a") as lock, ExitStack() as outputs:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.resume and summary.is_file():
            previous = json.loads(summary.read_text(encoding="utf-8"))
            if (
                previous["config_sha256"] == config_hash
                and previous["scenario_hashes_sha256"] == scenario_hash
                and previous["env_steps"] == config.total_timesteps
                and recorder.curve.is_file()
            ):
                print(f"{args.method} seed {args.seed}: already complete", flush=True)
                return
        summary.unlink(missing_ok=True)
        print(
            f"{args.method} seed {args.seed}: {config.total_timesteps} training steps "
            f"on {len(training)} scenarios, {len(recorder.scenarios)} validation cases",
            flush=True,
        )
        on_update = recorder
        if config.curriculum:
            log_dir = args.results_dir / "curriculum"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{args.method}_seed{args.seed}.csv"
            stream = outputs.enter_context(log_path.open("w", newline="", encoding="utf-8"))
            curriculum = CurriculumLog(stream)

            def record_update(agent, update) -> None:
                curriculum(agent, update)
                recorder(agent, update)

            on_update = record_update
        result = fit(config, training, on_update=on_update)
        report = {
            "method": args.method,
            "seed": args.seed,
            "env_steps": result.env_steps,
            "wall_clock_s": result.wall_clock_s,
            "training_outcomes": result.episode_outcomes,
            "config": asdict(config),
            "config_sha256": config_hash,
            "scenario_hashes_sha256": scenario_hash,
        }
        data = json.dumps(report, indent=2) + "\n"
        temp = summary.with_suffix(".tmp")
        temp.write_text(data, encoding="utf-8")
        temp.replace(summary)
        print(data, end="", flush=True)


if __name__ == "__main__":
    main()
