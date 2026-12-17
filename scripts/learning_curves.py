"""Compute validation data efficiency and plot all 15 training curves."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from train import SEEDS  # noqa: E402

from whnav.agents.data_efficiency import curve_auc, paired_bootstrap, steps_to_threshold  # noqa: E402
from whnav.agents.experiments import METHODS  # noqa: E402
from whnav.eval.results import METHOD_LABELS, read_rows  # noqa: E402

COLORS = dict(zip(METHODS, ("#24689a", "#a85a12", "#237554"), strict=True))


def main() -> None:
    """Generate a figure, per-run and paired tables, and a short results paragraph."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=Path("results/curves"))
    parser.add_argument("--out", type=Path, default=Path("results/data_efficiency"))
    parser.add_argument("--config", type=Path, default=Path("configs/data_efficiency.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    threshold = config["success_threshold"]
    args.out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    ax.axhline(threshold, color="#5a5a5a", linewidth=1, linestyle="--", label="Success threshold")
    rows = {}
    common_steps = None
    for method in METHODS:
        rates = []
        for seed in SEEDS:
            path = args.curves / f"{method}_seed{seed}.csv"
            data = read_rows(path)
            if set(data.method) != {method} or set(data.train_seed) != {seed}:
                raise ValueError(f"validation rows do not match {path.name}")
            steps = data.env_steps.tolist()
            if common_steps is None:
                common_steps = steps
            elif steps != common_steps:
                raise ValueError(f"{path.name} uses a different evaluation schedule")
            success = data.success_rate.tolist()
            curve = list(zip(steps, success, strict=True))
            hit = steps_to_threshold(curve, threshold)
            rows[method, seed] = {
                "method": method,
                "seed": seed,
                "steps_to_threshold": "not reached" if hit is None else hit,
                "normalized_auc": curve_auc(curve),
                "final_success": success[-1],
            }
            rates.append(success)
            ax.plot(steps, success, color=COLORS[method], alpha=0.30, linewidth=0.9)
        ax.plot(
            common_steps,
            np.mean(rates, axis=0),
            color=COLORS[method],
            linewidth=2.5,
            label=METHOD_LABELS[method],
        )
    ax.set(xlabel="Environment steps", ylabel="Validation success rate", ylim=(0, 1.02))
    ax.grid(axis="y", color="#e3e3e3")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "learning_curves.png", dpi=180)
    plt.close(fig)

    with (args.out / "per_run.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())

    pairs = []
    for seed in SEEDS:
        recurrent = rows["rppo", seed]
        aux = rows["rppo_aux", seed]
        pairs.append(
            {
                "seed": seed,
                "rppo_auc": recurrent["normalized_auc"],
                "rppo_aux_auc": aux["normalized_auc"],
                "auc_difference": aux["normalized_auc"] - recurrent["normalized_auc"],
                "rppo_steps_to_threshold": recurrent["steps_to_threshold"],
                "rppo_aux_steps_to_threshold": aux["steps_to_threshold"],
            }
        )
    with (args.out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)

    deltas = [pair["auc_difference"] for pair in pairs]
    low, high = paired_bootstrap(
        deltas, seed=config["bootstrap_seed"], n_resamples=config["bootstrap_resamples"]
    )
    parts = []
    for method in METHODS:
        group = [rows[method, seed] for seed in SEEDS]
        hits = sum(row["steps_to_threshold"] != "not reached" for row in group)
        parts.append(
            f"{METHOD_LABELS[method]} reached {threshold:.0%} in {hits}/{len(SEEDS)} seeds "
            f"(mean normalized AUC {mean(row['normalized_auc'] for row in group):.3f})"
        )
    description = (
        "## Validation data efficiency\n\n"
        + ". ".join(parts)
        + ". "
        + f"The paired method-3 minus method-2 mean AUC difference was {mean(deltas):+.3f} "
        + f"(95% seed-bootstrap interval [{low:+.3f}, {high:+.3f}]). "
        + "AUC averages validation success between the first and last logged evaluations. "
        + "Runs below the threshold throughout are retained in the per-seed table.\n"
    )
    (args.out / "summary.md").write_text(description, encoding="utf-8")
    print(description)


if __name__ == "__main__":
    main()
