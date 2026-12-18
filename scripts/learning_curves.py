"""Compute validation data efficiency and plot all 15 training curves."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from train import SEEDS  # noqa: E402

from whnav.agents.data_efficiency import curve_auc, paired_bootstrap, steps_to_threshold  # noqa: E402
from whnav.agents.experiments import METHODS  # noqa: E402
from whnav.eval.results import METHOD_LABELS, read_rows  # noqa: E402

COLORS = dict(zip(METHODS, ("#24689a", "#a85a12", "#237554"), strict=True))
STAGES = {"stage0": ("Short goals", "#9ecae1"), "ordered": ("Ordered paths", "#756bb1"),
          "full": ("Full mixture", "#216b4a")}


def plot_aux_auc(ax, curves, steps) -> None:
    """Plot masked occupancy AUROC for each auxiliary seed and their mean."""
    traces = []
    for (method, _), data in curves.items():
        if method == "rppo_aux" and "aux_auc" in data:
            values = np.asarray([float(value) if value != "" else np.nan for value in data.aux_auc])
            traces.append(values)
            ax.plot(steps, values, color=COLORS[method], alpha=0.30, linewidth=0.9)
    values = np.asarray(traces)
    count = np.isfinite(values).sum(axis=0)
    average = np.divide(
        np.nansum(values, axis=0), count, out=np.full(len(steps), np.nan), where=count > 0,
    )
    ax.plot(steps, average, color=COLORS["rppo_aux"], linewidth=2.5, label="Seed mean")
    ax.axhline(0.5, color="#5a5a5a", linestyle="--", linewidth=1, label="Constant scores")
    ax.set(ylabel="Masked occupancy AUROC", ylim=(0, 1.02))
    ax.legend(loc="lower right", frameon=False)


def plot_curriculum(ax_k, ax_stage, curves, steps) -> None:
    """Show the recorded k and curriculum stage at the validation steps."""
    stage_index = {stage: index for index, stage in enumerate(STAGES)}
    stage_data, labels = [], []
    for method in METHODS:
        labeled = False
        for seed in SEEDS:
            data = curves[method, seed]
            if "curriculum_stage" not in data:
                continue
            k = [float(value) if value != "" else np.nan for value in data.curriculum_k]
            label = METHOD_LABELS[method] if not labeled else None
            ax_k.step(steps, k, where="post", color=COLORS[method], alpha=0.55, label=label)
            labeled = True
            stage_data.append([stage_index.get(stage, np.nan) for stage in data.curriculum_stage])
            labels.append(f"{method} {seed}")
    ax_k.set(ylabel="Curriculum k", yticks=range(2, 15, 2))
    ax_k.legend(loc="upper left", frameon=False)
    # Give each observation a band bounded by midpoints to its neighboring evaluations.
    steps = np.asarray(steps)
    edges = np.r_[steps[0], (steps[:-1] + steps[1:]) / 2, steps[-1]]
    ax_stage.pcolormesh(
        edges, np.arange(len(labels) + 1), np.asarray(stage_data),
        cmap=ListedColormap([color for _, color in STAGES.values()]),
        vmin=-0.5, vmax=len(STAGES) - 0.5,
    )
    ax_stage.set(yticks=np.arange(len(labels)) + 0.5, yticklabels=labels, ylabel="Curriculum stage")
    ax_stage.invert_yaxis()
    ax_stage.tick_params(axis="y", labelsize=8, length=0)
    ax_stage.legend(
        handles=[Patch(color=color, label=label) for label, color in STAGES.values()],
        loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False,
    )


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

    curves = {
        (method, seed): read_rows(args.curves / f"{method}_seed{seed}.csv")
        for method in METHODS for seed in SEEDS
    }
    has_aux = any("aux_auc" in data for (method, _), data in curves.items() if method == "rppo_aux")
    has_curriculum = any("curriculum_stage" in data for data in curves.values())
    heights = [3.2] + ([2.1] if has_aux else []) + ([2.1, 3.3] if has_curriculum else [])
    fig, axes = plt.subplots(
        len(heights), 1, squeeze=False, sharex=True, height_ratios=heights,
        figsize=(9.3, sum(heights) + 1.5), layout="constrained",
    )
    ax = axes[0, 0]
    ax.axhline(threshold, color="#5a5a5a", linewidth=1, linestyle="--", label="Success threshold")
    rows = {}
    common_steps = None
    for method in METHODS:
        rates = []
        for seed in SEEDS:
            path = args.curves / f"{method}_seed{seed}.csv"
            data = curves[method, seed]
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
    ax.set(ylabel="Validation success rate", ylim=(0, 1.02))
    ax.grid(axis="y", color="#e3e3e3")
    ax.legend(loc="upper left", frameon=False)
    if has_aux:
        plot_aux_auc(axes[1, 0], curves, common_steps)
    if has_curriculum:
        plot_curriculum(axes[-2, 0], axes[-1, 0], curves, common_steps)
    axes[-1, 0].set_xlabel("Environment steps")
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
