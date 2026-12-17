"""Measure CPU training throughput for PPO4 or recurrent PPO on the v2 train split.

Before the trainer PRs merge, run this script with the matching trainer checkout
on PYTHONPATH and run from that checkout so its configs and scenarios are used.
"""

import argparse
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import torch

from whnav.env.scenarios import load_scenarios

CONFIGS = {"ppo4": "ppo4_nooutage", "rppo": "rppo"}


def cpu_model() -> str:
    """Read the chip name on macOS, falling back to the machine architecture."""
    if platform.system() == "Darwin":
        output = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "-json"], stderr=subprocess.DEVNULL
        )
        info = json.loads(output)["SPHardwareDataType"][0]
        return info.get("chip_type") or info.get("cpu_type") or platform.machine()
    return platform.processor() or platform.machine()


def benchmark(
    job: int, *, method: str, config_path: Path, steps: int, threads: int
) -> tuple[int, float, float]:
    """Time a single complete training run in this process."""
    torch.set_num_threads(threads)
    scenarios = load_scenarios("train", "scenarios", hashes="configs/scenario_hashes.json")
    configs = import_module("whnav.agents.config")
    if method == "ppo4":
        config = configs.load_ppo_config(config_path)
        if config.frame_stack != 4:
            raise ValueError("ppo4 benchmark requires frame_stack=4")
        trainer = import_module("whnav.agents.ppo")
    else:
        config = configs.load_recurrent_config(config_path)
        trainer = import_module("whnav.agents.recurrent_ppo")
    config = replace(config, total_timesteps=steps, seed=config.seed + job)
    started = perf_counter()
    result = trainer.train(config, scenarios)
    return result.env_steps, started, perf_counter()


def main() -> None:
    """Run independent training jobs and report their combined env steps per second."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=CONFIGS, required=True)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.threads, args.jobs) < 1:
        parser.error("--steps, --threads and --jobs must be positive")
    config = args.config or Path("configs", CONFIGS[args.method] + ".json")
    if not config.is_file():
        parser.error(f"{config} is missing. See the matching trainer PR or specify --config.")
    run = partial(
        benchmark, method=args.method, config_path=config, steps=args.steps, threads=args.threads
    )
    if args.jobs == 1:
        timings = [run(0)]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
            timings = list(pool.map(run, range(args.jobs)))
    total = sum(steps for steps, _, _ in timings)
    wall_clock_s = max(end for _, _, end in timings) - min(start for _, start, _ in timings)
    print(
        json.dumps(
            {
                "method": args.method,
                "cpu_model": cpu_model(),
                "jobs": args.jobs,
                "torch_threads_per_job": args.threads,
                "total_env_steps": total,
                "wall_clock_s": wall_clock_s,
                "aggregate_env_steps_per_s": total / wall_clock_s,
                "per_job_env_steps_per_s": [steps / (end - start) for steps, start, end in timings],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
