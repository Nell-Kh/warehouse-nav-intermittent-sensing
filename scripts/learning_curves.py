"""Compute validation data efficiency and plot all 15 training curves."""

import argparse
import csv
import json
from collections.abc import Iterable, Sequence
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


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a nonempty table in column order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: Iterable[Sequence[object]]) -> str:
    """Render a Markdown table in the supplied row order."""
    cells = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in cells)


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
    ax_k.legend(loc="lower right", frameon=False)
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
    parser.add_argument("--report", type=Path, help="Also write the full Markdown report here")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    thresholds = {"primary": config["success_threshold"]}
    hit_fields = {"primary": "steps_to_threshold"}
    if "secondary_success_threshold" in config:
        thresholds["secondary"] = config["secondary_success_threshold"]
        hit_fields["secondary"] = "steps_to_secondary_threshold"
    if not 0 < thresholds["primary"] <= 1 or (
        "secondary" in thresholds and not thresholds["primary"] < thresholds["secondary"] <= 1
    ):
        raise ValueError("success thresholds must be in (0, 1] and increase in priority order")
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
    for role, threshold in thresholds.items():
        ax.axhline(
            threshold, color="#5a5a5a", linewidth=1,
            linestyle="--" if role == "primary" else ":",
            label=f"{threshold:.0%} {role} threshold",
        )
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
            crossings = {}
            for role, threshold in thresholds.items():
                hit = steps_to_threshold(curve, threshold)
                crossings[hit_fields[role]] = "not reached" if hit is None else hit
            rows[method, seed] = {
                "method": method,
                "seed": seed,
                **crossings,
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

    write_table(args.out / "per_run.csv", list(rows.values()))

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
                **{f"rppo_{field}": recurrent[field] for field in hit_fields.values()},
                **{f"rppo_aux_{field}": aux[field] for field in hit_fields.values()},
            }
        )
    write_table(args.out / "paired.csv", pairs)

    deltas = [pair["auc_difference"] for pair in pairs]
    low, high = paired_bootstrap(
        deltas, seed=config["bootstrap_seed"], n_resamples=config["bootstrap_resamples"]
    )
    groups = {method: [rows[method, seed] for seed in SEEDS] for method in METHODS}
    threshold_rows = [
        {
            "role": role, "threshold": threshold, "seeds_per_method": len(SEEDS),
            **{
                method: sum(row[hit_fields[role]] != "not reached" for row in group)
                for method, group in groups.items()
            },
        }
        for role, threshold in thresholds.items()
    ]
    write_table(args.out / "thresholds.csv", threshold_rows)
    threshold_table = markdown_table(
        ["Threshold", "Role", "PPO4", "RPPO", "RPPO Aux"],
        [
            [f"{row['threshold']:.0%}", row["role"], *(f"{row[m]}/{len(SEEDS)}" for m in METHODS)]
            for row in threshold_rows
        ],
    )
    mean_table = markdown_table(
        ["Method", "Mean normalized AUC", "Mean final validation success"],
        [
            [
                method, f"{mean(row['normalized_auc'] for row in group):.3f}",
                f"{mean(row['final_success'] for row in group):.1%}",
            ]
            for method, group in groups.items()
        ],
    )
    primary = thresholds["primary"]
    rationale = (
        f"At least one seed of each method reached the {primary:.0%} primary threshold. "
        if all(threshold_rows[0][method] for method in METHODS) else ""
    )
    description = (
        "## Validation data efficiency\n\n"
        + rationale
        + "Each cell below counts seeds that reached the threshold at a logged evaluation. "
        + "All five seeds per method remain in the denominator.\n\n"
        + threshold_table
        + "\n\n"
        + mean_table
        + "\n\n"
        + f"The paired method-3 minus method-2 mean AUC difference was {mean(deltas):+.3f} "
        + f"(95% seed-bootstrap interval [{low:+.3f}, {high:+.3f}]). "
        + "AUC averages validation success between the first and last logged evaluations.\n"
    )
    (args.out / "summary.md").write_text(description, encoding="utf-8")
    if args.report is not None:
        per_seed = markdown_table(
            ["Method", "Seed", *(f"First step at {t:.0%}" for t in thresholds.values()),
             "Normalized AUC", "Final validation success"],
            [
                [
                    row["method"], row["seed"],
                    *(row[field] for field in hit_fields.values()),
                    f"{row['normalized_auc']:.3f}", f"{row['final_success']:.1%}",
                ]
                for row in rows.values()
            ],
        )
        paired = markdown_table(
            ["Seed", "Method 3 minus method 2 normalized AUC"],
            [[pair["seed"], f"{pair['auc_difference']:+.3f}"] for pair in pairs],
        )
        command = "python scripts/learning_curves.py --report report/results_data_efficiency.md"
        args.report.write_text(
            f"{description}\n{per_seed}\n\n{paired}\n\n"
            f"Run `{command}` to regenerate this report, the figure and the tables.\n",
            encoding="utf-8",
        )
    print(description)


if __name__ == "__main__":
    main()
