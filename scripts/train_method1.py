"""Train PPO4 or recurrent PPO on no-outage scenarios and compare with privileged A*."""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch

from whnav.agents.config import load_ppo_config, load_recurrent_config
from whnav.agents.policy_controller import PolicyController
from whnav.agents.ppo import train
from whnav.agents.recurrent_ppo import train as train_recurrent
from whnav.env.scenarios import load_scenarios
from whnav.eval.results import EpisodeResult
from whnav.eval.runner import evaluate
from whnav.planners.references import PrivilegedAStar


def summarize(episodes: Sequence[EpisodeResult]) -> dict[str, int | float]:
    """Report outcome rates and check returns against the SPEC reward bounds."""
    n = len(episodes)
    counts = Counter(episode.outcome for episode in episodes)
    returns = [episode.episode_return for episode in episodes]
    if min(returns) < -1.5 or max(returns) > 1.0:
        raise RuntimeError("episode returns fall outside [-1.5, 1]")
    return {
        "n": n,
        "success_rate": counts["success"] / n,
        "collision_rate": counts["collision"] / n,
        "deadline_rate": counts["deadline"] / n,
        "mean_return": sum(returns) / n,
        "min_return": min(returns),
        "max_return": max(returns),
    }


def main() -> None:
    """Train on version-2 train scenarios and measure on held-out val cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo4", "rppo"), default="ppo4")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int, help="override the training-step budget")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-jobs", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.eval_jobs < 1:
        parser.error("--threads and --eval-jobs must be positive")
    torch.set_num_threads(args.threads)

    config_path = args.config or Path("configs", f"{args.method}_nooutage.json")
    loader = load_ppo_config if args.method == "ppo4" else load_recurrent_config
    config = loader(config_path)
    if args.steps is not None:
        config = replace(config, total_timesteps=args.steps)
    if args.method == "ppo4" and config.frame_stack != 4:
        parser.error("method ppo4 requires a four-frame stack")

    hashes = Path("configs/scenario_hashes.json")
    train_split = load_scenarios("train", "scenarios", hashes=hashes)
    val_split = load_scenarios("val", "scenarios", hashes=hashes)
    training = [scenario for scenario in train_split if scenario.pattern == "none"]
    validation = [scenario for scenario in val_split if scenario.pattern == "none"]
    if not training or not validation:
        parser.error("both splits must contain no-outage cases")

    print(
        f"Training on {len(training)} scenarios for {config.total_timesteps} steps",
        file=sys.stderr,
    )
    if args.method == "ppo4":
        result = train(config, training)
    else:
        result = train_recurrent(config, training)
    policy = evaluate(
        partial(PolicyController, result.agent, k=config.frame_stack, method=args.method),
        validation,
        method=args.method,
        train_seed=config.seed,
        n_jobs=args.eval_jobs,
    )
    reference = evaluate(
        PrivilegedAStar, validation, method="privileged", n_jobs=args.eval_jobs
    )
    print(
        json.dumps(
            {
                "method": args.method,
                "config": asdict(config),
                "n_train": len(training),
                "env_steps": result.env_steps,
                "wall_clock_s": result.wall_clock_s,
                "env_steps_per_s": result.env_steps / result.wall_clock_s,
                "training_outcomes": result.episode_outcomes,
                "first_update": asdict(result.updates[0]),
                "last_update": asdict(result.updates[-1]),
                args.method: summarize(policy),
                "privileged": summarize(reference),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
