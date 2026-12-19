"""Train a learned PPO policy with stage 0 and measure v2 no-outage validation."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from whnav.agents.checkpoints import save_checkpoint
from whnav.agents.experiments import fit, load_method_config
from whnav.agents.frame_stack import FrameStack
from whnav.agents.policy_controller import PolicyController
from whnav.env.scenarios import load_scenarios
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.runner import evaluate
from whnav.planners.references import PrivilegedAStar

TARGET = 48


class TargetReached(Exception):
    """End the diagnostic after saving a passing checkpoint in the full mixture."""


def write_json(path: Path, value: object) -> None:
    """Publish a complete JSON snapshot for another process to read."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    """Run a single CPU policy and record curriculum statistics at every update."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo4", "rppo"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-interval", type=int, default=250_000)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.threads, args.eval_interval) < 1:
        parser.error("thread count and evaluation interval must be positive")

    torch.set_num_threads(args.threads)
    config = load_method_config(args.method, args.config)
    if not config.curriculum:
        parser.error("enable curriculum in the training config")
    hashes = "configs/scenario_hashes.json"
    train = [
        case
        for case in load_scenarios("train", "scenarios", hashes=hashes)
        if case.pattern == "none"
    ]
    val = [
        case for case in load_scenarios("val", "scenarios", hashes=hashes) if case.pattern == "none"
    ]
    reference_eps = evaluate(PrivilegedAStar, val, method="privileged")
    reference = sum(ep.outcome == "success" for ep in reference_eps)
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"{args.method}: {len(train)} train cases; privileged A* {reference}/{len(val)} on val",
        flush=True,
    )

    metadata_env = WarehouseEnv(train)
    if config.frame_stack > 1:
        metadata_env = FrameStack(metadata_env, config.frame_stack)
    space, action_count = metadata_env.observation_space, metadata_env.action_space.n
    metadata_env.close()

    started = perf_counter()
    next_eval = args.eval_interval
    rows = []
    best = None
    best_score = (-1, float("-inf"))
    last_stage = None
    target_reached = False
    fields = (
        "env_steps",
        "k",
        "stage",
        "rolling_success_rate",
        "rolling_episodes",
        "threshold",
        "relaxed_at_step",
        "entropy",
    )
    with (args.out / "updates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def evaluate_update(agent, update) -> None:
            """Record curriculum changes and evaluate on the scheduled rollout boundaries."""
            nonlocal next_eval, best, best_score, last_stage
            curriculum = update.curriculum
            assert curriculum is not None
            metrics = asdict(curriculum)
            writer.writerow({"env_steps": update.env_steps, "entropy": update.entropy, **metrics})
            stream.flush()

            stage_key = (curriculum.stage, curriculum.k, curriculum.threshold)
            if stage_key != last_stage:
                print(
                    json.dumps({"env_steps": update.env_steps, "curriculum": metrics}), flush=True
                )
                last_stage = stage_key

            steps = update.env_steps
            if steps < next_eval and steps != config.total_timesteps:
                return
            nominal = min(next_eval, config.total_timesteps)
            while next_eval <= steps:
                next_eval += args.eval_interval
            episodes = evaluate(
                partial(PolicyController, agent, k=config.frame_stack, method=args.method),
                val,
                method=args.method,
                train_seed=config.seed,
            )
            counts = Counter(episode.outcome for episode in episodes)
            row = {
                "env_steps": steps,
                "scheduled_env_steps": nominal,
                "n": len(episodes),
                "successes": counts["success"],
                "collisions": counts["collision"],
                "deadlines": counts["deadline"],
                "mean_return": sum(episode.episode_return for episode in episodes) / len(episodes),
                **metrics,
            }
            rows.append(row)
            write_json(args.out / "validation.json", rows)
            print(json.dumps({"validation": row}), flush=True)
            score = (row["successes"], row["mean_return"])
            reached = row["successes"] >= TARGET and curriculum.stage == "full"
            if score > best_score or reached:
                best_score, best = score, row
                save_checkpoint(
                    args.out / "best.pt",
                    agent,
                    method=args.method,
                    config=config,
                    env_steps=steps,
                    space=space,
                    num_actions=action_count,
                )
            if reached:
                raise TargetReached

        try:
            fit(config, train, on_update=evaluate_update)
        except TargetReached:
            target_reached = True

    write_json(
        args.out / "report.json",
        {
            "method": args.method,
            "target_reached": target_reached,
            "wall_clock_s": perf_counter() - started,
            "config": asdict(config),
            "privileged_successes": reference,
            "best": best,
            "final": rows[-1],
        },
    )


if __name__ == "__main__":
    main()
