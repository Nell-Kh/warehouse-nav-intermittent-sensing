"""Publication figures and tables for navigation outcomes (EVAL-5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter

from whnav.eval.controller import METHODS
from whnav.eval.metrics import per_run_means
from whnav.eval.results import METHOD_LABELS
from whnav.eval.stats import compare_methods

METHOD_COLORS = dict(
    zip(
        METHODS,
        (
            "#24618b",
            "#ad4f17",
            "#16775d",
            "#78498c",
            "#836415",
            "#1e7885",
            "#505a66",
        ),
        strict=True,
    )
)
METHOD_MARKERS = dict(zip(METHODS, ("o", "s", "^", "D", "v", "P", "X"), strict=True))

_LEARNED_METHODS = ("ppo4", "rppo", "rppo_aux")
_OUTCOMES = ("success", "collision", "deadline")
_CONTRASTS = ("Method 3 − Method 2", "Method 2 − Method 1", "Best RL − planner")
_INTERVAL_COLUMNS = (
    "contrast",
    "method",
    "reference",
    "d",
    "p",
    "difference",
    "ci_low",
    "ci_high",
    "alpha",
    "excludes_zero",
)
_SEED_COLUMNS = (*_INTERVAL_COLUMNS, "seed_method", "train_seed", "success_rate", "seed_difference")
_REPORT_STYLE = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
}


@dataclass(frozen=True)
class _HeatmapPanel:
    """Values and confidence marks for one annotated heatmap."""

    title: str
    values: np.ndarray
    color: str = "#222222"
    marked: np.ndarray | None = None


def write_navigation_report(
    episodes: pd.DataFrame,
    directory: str | Path,
    *,
    n_boot: int = 10_000,
    rng: np.random.Generator | None = None,
) -> list[Path]:
    """Write navigation figures and their underlying tables for one result split.

    The best RL method is selected by overall mean seed success on the supplied
    split. Its per-cell intervals use a Bonferroni adjustment across the
    available learned methods. Every heatmap comparison resamples shared bases.
    """
    if episodes.empty or not episodes["method"].isin(METHODS).all():
        raise ValueError("navigation figures require episode results for known methods")
    if episodes["split"].nunique(dropna=False) != 1:
        raise ValueError("navigation figures require exactly one scenario split")
    if episodes.duplicated(["method", "train_seed", "scenario_id"]).any():
        raise ValueError("each method, seed and scenario must identify exactly one episode")
    outage = episodes["pattern"].isin(("scattered", "consecutive"))
    fractions = episodes.loc[outage, "f"].unique()
    if len(fractions) != 1 or not 0 < fractions[0] < 1:
        raise ValueError("outage episodes must share one expected missing fraction f")
    consecutive = episodes.loc[episodes["pattern"].eq("consecutive")]
    if consecutive.empty:
        raise ValueError("duration heatmaps require consecutive-outage results")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    present = set(episodes["method"])
    methods = [method for method in METHODS if method in present]
    rng = np.random.default_rng(0) if rng is None else rng
    rates = [f"{outcome}_rate" for outcome in _OUTCOMES]
    runs = per_run_means(episodes)
    means = runs.groupby(["method", "pattern", "d", "p"], as_index=False)[rates].mean()
    mean_consecutive = means.loc[means["pattern"].eq("consecutive")]
    durations = sorted(consecutive["d"].unique())
    probabilities = sorted(consecutive["p"].unique())
    whole_runs = per_run_means(episodes, by=("method", "train_seed"))
    overall = whole_runs.groupby("method")[[*rates, "steps_to_goal"]].mean().loc[methods]
    overall["n_runs"] = whole_runs.groupby("method").size()
    overall["n_episodes"] = whole_runs.groupby("method")["n_episodes"].sum()
    learned = [method for method in _LEARNED_METHODS if method in methods]
    best = max(learned, key=lambda method: overall.at[method, "success_rate"]) if learned else None
    intervals, seeds = _differences(consecutive, best, len(learned), n_boot, rng)

    paths = []
    for stem, frame in (
        ("navigation_by_seed", runs),
        ("navigation_overall", overall.reset_index()),
        ("difference_intervals", intervals),
        ("difference_by_seed", seeds),
    ):
        path = directory / f"{stem}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)

    with mpl.rc_context(_REPORT_STYLE):
        for outcome in _OUTCOMES:
            panels = [
                _HeatmapPanel(
                    METHOD_LABELS[method],
                    _matrix(
                        mean_consecutive.loc[mean_consecutive["method"].eq(method)],
                        f"{outcome}_rate",
                        durations,
                        probabilities,
                    ),
                    METHOD_COLORS[method],
                )
                for method in methods
            ]
            fig = _heatmaps(panels, durations, probabilities, f"{outcome.title()} rate (%)")
            paths.extend(_save_figure(fig, directory, f"{outcome}_heatmaps"))

        panels = []
        for contrast in _CONTRASTS:
            rows = intervals.loc[intervals["contrast"].eq(contrast)]
            title = (
                f"{contrast} ({METHOD_LABELS[best]})"
                if contrast == _CONTRASTS[2] and best
                else contrast
            )
            panels.append(
                _HeatmapPanel(
                    title,
                    _matrix(rows, "difference", durations, probabilities),
                    marked=_matrix(rows, "excludes_zero", durations, probabilities) == 1,
                )
            )
        paths.extend(
            _save_figure(
                _heatmaps(
                    panels,
                    durations,
                    probabilities,
                    "Success difference (percentage points)",
                    difference=True,
                ),
                directory,
                "success_differences",
            )
        )
        paths.extend(
            _save_figure(
                _outage_bars(episodes.loc[outage], methods, float(fractions[0])),
                directory,
                "outage_comparison",
            )
        )
        paths.extend(_save_figure(_no_outage(means, methods), directory, "no_outage_control"))
        paths.extend(_save_figure(_outcome_bars(overall, methods), directory, "overall_outcomes"))
    return paths


def _differences(
    episodes: pd.DataFrame, best: str | None, n_learned: int, n_boot: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute success contrasts and individual seed values for every comparable cell."""
    estimates, seeds = [], []
    pairs = (("rppo_aux", "rppo"), ("rppo", "ppo4"), (best, "planner"))
    for (d, p), group in episodes.groupby(["d", "p"]):
        present = set(group["method"])
        for i, ((method, reference), name) in enumerate(zip(pairs, _CONTRASTS, strict=True)):
            if method not in present or reference not in present:
                continue
            # Simultaneous coverage across candidates permits selecting the overall winner.
            alpha = 0.05 / n_learned if i == 2 else 0.05
            result = compare_methods(
                group,
                method,
                reference,
                n_boot=n_boot,
                alpha=alpha,
                rng=rng,
                resample_bases=True,
            )
            low, high = result.ci
            row = dict(
                contrast=name,
                method=method,
                reference=reference,
                d=d,
                p=p,
                difference=result.mean_difference,
                ci_low=low,
                ci_high=high,
                alpha=alpha,
                excludes_zero=(low > 0 or high < 0),
            )
            estimates.append(row)
            differences = result.differences_by_seed or {}
            for owner, values in (
                (method, result.method_by_seed),
                (reference, result.reference_by_seed),
            ):
                for seed, rate in values.items():
                    seeds.append(
                        dict(
                            row,
                            seed_method=owner,
                            train_seed=seed,
                            success_rate=rate,
                            seed_difference=differences.get(seed) if owner == method else None,
                        )
                    )
    return pd.DataFrame(estimates, columns=_INTERVAL_COLUMNS), pd.DataFrame(
        seeds, columns=_SEED_COLUMNS
    )


def _matrix(
    frame: pd.DataFrame, value: str, durations: list[int], probabilities: list[float]
) -> np.ndarray:
    """Align all panels to the same axes and leave missing cells undefined."""
    grid = frame.pivot(index="d", columns="p", values=value)
    return grid.reindex(index=durations, columns=probabilities).to_numpy(dtype=float)


def _heatmaps(
    panels: list[_HeatmapPanel],
    durations: list[int],
    probabilities: list[float],
    caption: str,
    *,
    difference: bool = False,
) -> Figure:
    """Draw annotated vector cells with one colour scale for the entire figure."""
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(6.5, 2.15 * rows + 0.55), layout="constrained", squeeze=False
    )
    cmap = mpl.colormaps["RdBu" if difference else "viridis"].with_extremes(bad="#edf0f3")
    if difference:
        values = np.concatenate([panel.values.ravel() for panel in panels])
        limit = max(0.1, float(np.max(np.abs(values[np.isfinite(values)]), initial=0)))
        lo, hi = -limit, limit
    else:
        lo, hi = 0.0, 1.0

    active_axes = []
    for ax, panel in zip(axes.flat, panels, strict=False):
        active_axes.append(ax)
        mesh = ax.pcolormesh(
            panel.values,
            vmin=lo,
            vmax=hi,
            cmap=cmap,
            shading="flat",
            edgecolors=(1, 1, 1, 0.35),
            linewidth=0.25,
        )
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(probabilities)) + 0.5, [f"{p:g}" for p in probabilities])
        ax.set_yticks(np.arange(len(durations)) + 0.5, durations)
        ax.set_title(fill(panel.title, 24), color=panel.color)
        if not np.isfinite(panel.values).any():
            ax.text(
                0.5, 0.5, "No matching results", transform=ax.transAxes, ha="center", va="center"
            )
            continue
        for (row, col), value in np.ndenumerate(panel.values):
            if np.isfinite(value):
                rgb = mesh.cmap(mesh.norm(value))[:3]
                color = "#ffffff" if np.dot(rgb, [0.2126, 0.7152, 0.0722]) < 0.53 else "#202020"
                if difference:
                    precision = 1 if abs(value) < 0.005 else 0
                    label = f"{100 * value:+.{precision}f}" if value else "0"
                    if panel.marked is not None and panel.marked[row, col]:
                        ax.text(col + 0.8, row + 0.25, "*", color=color, ha="center", va="center")
                else:
                    label = f"{100 * value:.0f}"
            else:
                color, label = "#4b545c", "–"
            ax.text(col + 0.5, row + 0.5, label, color=color, ha="center", va="center")
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    formatter = (
        FuncFormatter(lambda value, _: f"{100 * value:+g}" if value else "0")
        if difference
        else PercentFormatter(1)
    )
    colorbar = fig.colorbar(mesh, ax=active_axes, label=caption, format=formatter, shrink=0.83)
    colorbar.solids.set_rasterized(False)
    label = "Rule adherence p"
    if difference:
        label += "\n* CI excludes zero. Best RL intervals account for method selection."
    fig.supxlabel(label, fontsize=9)
    fig.supylabel("Outage duration d (steps)", fontsize=9)
    return fig


def _label_methods(ax: Axes, methods: list[str]) -> None:
    """Label bar rows in the common method order and palette."""
    ax.set_yticks(range(len(methods)), [fill(METHOD_LABELS[method], 28) for method in methods])
    for label, method in zip(ax.get_yticklabels(), methods, strict=True):
        label.set_color(METHOD_COLORS[method])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def _outage_bars(episodes: pd.DataFrame, methods: list[str], fraction: float) -> Figure:
    """Compare outage patterns at the same expected f, showing each run."""
    rates = per_run_means(episodes, by=("method", "train_seed", "pattern"))
    fig, ax = plt.subplots(figsize=(6.5, 1.25 + 0.51 * len(methods)), layout="constrained")
    styles = (("scattered", -0.19, ""), ("consecutive", 0.19, "///"))
    for i, method in enumerate(methods):
        color = METHOD_COLORS[method]
        for pattern, offset, hatch in styles:
            runs = rates.loc[
                rates["method"].eq(method) & rates["pattern"].eq(pattern), "success_rate"
            ]
            if runs.empty:
                continue
            y = i + offset
            ax.barh(y, runs.mean(), height=0.34, color=color, edgecolor="white", hatch=hatch)
            positions = y + np.linspace(-0.145, 0.145, len(runs)) if len(runs) > 1 else [y]
            ax.scatter(
                runs,
                positions,
                marker=METHOD_MARKERS[method],
                facecolor="white",
                edgecolor=color,
                s=12,
                linewidths=0.8,
                zorder=3,
                clip_on=False,
            )
    _label_methods(ax, methods)
    ax.set_xlabel(f"Success rate at expected missing fraction f = {fraction:g}")
    handles = [
        Patch(facecolor="#636d75", edgecolor="white", hatch=hatch, label=pattern.title())
        for pattern, _, hatch in styles
    ]
    handles.append(
        Line2D(
            [],
            [],
            color="#636d75",
            marker="o",
            markerfacecolor="white",
            linestyle="none",
            label="Individual run",
        )
    )
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncols=3,
        frameon=False,
    )
    return fig


def _no_outage(conditions: pd.DataFrame, methods: list[str]) -> Figure:
    """Show the no-outage success rate across the rule-adherence grid."""
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    control = conditions.loc[conditions["pattern"].eq("none")].sort_values("p")
    for method in methods:
        rates = control.loc[control["method"].eq(method)]
        if not rates.empty:
            ax.plot(
                rates["p"],
                rates["success_rate"],
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
                marker=METHOD_MARKERS[method],
                linewidth=1.6,
            )
    ax.set(xlabel="Rule adherence p", ylabel="Success rate without outages", ylim=(0, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    if ax.lines:
        grid = control["p"].unique()
        ax.set_xticks(grid, [f"{p:g}" for p in grid])
        fig.legend(loc="outside lower center", ncols=2, frameon=False)
    else:
        ax.text(
            0.5, 0.5, "No outage-free episodes", transform=ax.transAxes, ha="center", va="center"
        )
    return fig


def _outcome_bars(overall: pd.DataFrame, methods: list[str]) -> Figure:
    """Show success, collision and deadline rates together for every method."""
    fig, ax = plt.subplots(figsize=(6.5, 1.45 + 0.34 * len(methods)), layout="constrained")
    left = np.zeros(len(methods))
    for outcome, color in zip(_OUTCOMES, ("#286c81", "#b45c3c", "#666b77"), strict=True):
        rates = overall[f"{outcome}_rate"].to_numpy()
        ax.barh(
            range(len(methods)), rates, left=left, height=0.66, color=color, label=outcome.title()
        )
        for i, rate in enumerate(rates):
            if rate >= 0.1:
                ax.text(
                    left[i] + rate / 2, i, f"{rate:.0%}", ha="center", va="center", color="white"
                )
        left += rates
    _label_methods(ax, methods)
    ax.set_xlabel("Share of episodes")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    return fig


def _save_figure(fig: Figure, directory: Path, stem: str) -> tuple[Path, Path]:
    """Export vector PDF and 300-dpi PNG, then release the figure."""
    pdf, png = directory / f"{stem}.pdf", directory / f"{stem}.png"
    try:
        # Keep the report PDF unchanged when reproducing the same figure later.
        fig.savefig(pdf, metadata={"CreationDate": None})
        fig.savefig(png, dpi=300)
    finally:
        plt.close(fig)
    return pdf, png
