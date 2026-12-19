"""Generate navigation figures and tables from evaluation CSVs (EVAL-5)."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from whnav.eval.plots import write_navigation_report  # noqa: E402
from whnav.eval.results import METHODS, read_rows  # noqa: E402


def load_results(path: Path, split: str) -> pd.DataFrame:
    """Read one episode CSV or the runner's per-method CSV files for a split."""
    if path.is_file():
        paths = [path]
    else:
        paths = []
        for candidate in sorted((path / split).glob("*_seed*.csv")):
            method, _, seed = candidate.stem.rpartition("_seed")
            if method in METHODS and seed.removeprefix("-").isdigit():
                paths.append(candidate)
    if not paths:
        raise ValueError(f"no episode CSVs found under {path / split}")
    episodes = pd.concat([read_rows(file) for file in paths], ignore_index=True)
    if not episodes["split"].eq(split).all():
        raise ValueError(f"the episode CSVs must contain only the {split!r} split")
    return episodes


def main() -> None:
    """Read episode results and write the report's navigation figures and tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="results root or one CSV"
    )
    parser.add_argument("--split", choices=("dev", "val", "test"), default="test")
    parser.add_argument("--out", type=Path, default=Path("report/figures"))
    parser.add_argument("--n-boot", type=int, default=10_000, help="bootstrap replicates per cell")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap random seed")
    args = parser.parse_args()

    try:
        episodes = load_results(args.results, args.split)
        paths = write_navigation_report(
            episodes, args.out, n_boot=args.n_boot, rng=np.random.default_rng(args.seed)
        )
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(paths)} figure and table files to {args.out}")


if __name__ == "__main__":
    main()
