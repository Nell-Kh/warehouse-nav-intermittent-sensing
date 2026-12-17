"""Pilot figure for the report appendix, drawn from docs/pilot/*.csv.

python scripts/plot_pilot.py       # redraws docs/pilot/pilot.png without rerunning the pilot
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
STYLE = {  # one color and marker per method, the same in both panels
    "foresight": ("Perfect foresight", "#257de0", "s"),
    "privileged": ("Privileged A*", "#f47230", "o"),
    "lastseen": ("Last-seen A*", "#00b894", "^"),
    "freeze": ("Freeze", "#6a4ce2", "D"),
}
CHOSEN_WORKERS, CHOSEN_F, CHOSEN_D = 4, 0.4, (2, 4, 8, 11)


def _axes(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def _line(ax, x, y, method):
    label, color, marker = STYLE[method]
    ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, label=label)


def plot(out: Path) -> None:
    density = pd.read_csv(out / "density.csv").groupby(["method", "n_workers"])["success"].mean()
    durations = pd.read_csv(out / "durations.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))

    _axes(left, "(a) No outages: success by worker count", "workers on a 15 x 15 grid")
    for method in ("foresight", "privileged", "lastseen"):
        series = density[method]
        _line(left, series.index, series.values, method)
    left.axvline(CHOSEN_WORKERS, color=MUTED, linestyle=":", linewidth=1)
    left.annotate(
        "chosen",
        (CHOSEN_WORKERS, 0.05),
        xytext=(4, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
    )
    left.set_ylabel("success rate", color=MUTED)
    left.legend(frameon=False, fontsize=8, loc="lower right")

    _axes(
        right,
        f"(b) {CHOSEN_WORKERS} workers, f = {CHOSEN_F}: success by outage length",
        "outage length d (0 = none, 1 = scattered; shaded = chosen grid)",
    )
    chosen = durations[durations["f"] == CHOSEN_F]
    for method in ("lastseen", "freeze"):
        rows = chosen[chosen["method"] == method].sort_values("d")
        _line(right, rows["d"], rows["success"], method)
    for d in CHOSEN_D:
        right.axvline(d, color=GRID, linewidth=6, zorder=0)
    right.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out / "pilot.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/pilot"))
