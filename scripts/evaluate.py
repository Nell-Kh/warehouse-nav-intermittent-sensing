"""Evaluate the locked scenario split and write validated episode CSVs (EVAL-8)."""

import argparse
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from whnav.env.scenarios import load_scenarios
from whnav.eval.experiment import checkpoint_runs, reference_runs, run_evaluation


def main() -> None:
    """Run a complete final evaluation or a development/validation dry run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "val", "test"), default="test")
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/selected"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/checkpoints_manifest.json"))
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel scenario workers per run")
    parser.add_argument(
        "--references-only",
        action="store_true",
        help="dry run with the four deterministic controllers",
    )
    args = parser.parse_args()
    if args.split == "test" and args.references_only:
        parser.error("test is reserved for the full evaluation. Use dev or val for a dry run.")

    start = perf_counter()
    try:
        runs = reference_runs()
        if not args.references_only:
            runs.extend(
                checkpoint_runs(
                    args.manifest, args.checkpoints, require_complete=args.split == "test"
                )
            )
            if find_spec("whnav.agents.checkpoints") is None:
                raise ValueError(
                    "learned evaluation requires whnav.agents.checkpoints.load_controller from RL-5"
                )
        scenarios = load_scenarios(
            args.split, directory=args.scenarios, hashes="configs/scenario_hashes.json"
        )
        total = run_evaluation(
            scenarios, runs, split=args.split, results_dir=args.results, n_jobs=args.n_jobs
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    elapsed = perf_counter() - start
    print(
        f"Verified {total:,} rows from {len(runs)} runs × {len(scenarios)} scenarios "
        f"in {elapsed:.1f}s"
    )
    print(f"Results written to {args.results / args.split}")


if __name__ == "__main__":
    main()
