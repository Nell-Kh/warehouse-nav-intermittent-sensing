"""Frames for figures and the demo video (ENV-8).

``render_frame`` draws the true state next to what the robot sees:

- left, the warehouse: shelves dark, free cells light, workers orange, robot blue,
  goal green, and the 7x7 sensing window outlined. During an outage the outline
  turns red and dashed, labelled "SENSOR OFF";
- right, the observation: seen empty, seen worker and not observed in three greys;
- optionally a third panel with occupancy scores (method 3 or the planner).
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from whnav.env.grid import Cell, GridMap  # noqa: E402
from whnav.env.observation import WINDOW_RADIUS, Channel, Scalar  # noqa: E402

SHELF, FREE = "#3b3b3b", "#f4f4f4"
ROBOT, WORKER, GOAL = "#257de0", "#f47230", "#1a9e55"
WINDOW, OFF = "#191919", "#d62828"
VIEW_COLORS = (
    "#3b3b3b",
    "#ffffff",
    "#5c5c5c",
    "#c4c4c4",
)  # shelf, seen empty, seen worker, not observed
INK, MUTED = "#191919", "#666666"


def _map_panel(ax, grid: GridMap, title: str) -> None:
    blocked = np.asarray(grid.blocked, dtype=float)
    ax.imshow(blocked, cmap=ListedColormap([FREE, SHELF]), vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _robot_and_goal(ax, robot: Cell, goal: Cell) -> None:
    ax.add_patch(Rectangle((goal[1] - 0.4, goal[0] - 0.4), 0.8, 0.8, color=GOAL, zorder=3))
    ax.add_patch(Rectangle((robot[1] - 0.35, robot[0] - 0.35), 0.7, 0.7, color=ROBOT, zorder=5))


def _window(ax, grid: GridMap, robot: Cell, outage: bool) -> None:
    r0, c0 = max(robot[0] - WINDOW_RADIUS, 0), max(robot[1] - WINDOW_RADIUS, 0)
    r1 = min(robot[0] + WINDOW_RADIUS, grid.height - 1)
    c1 = min(robot[1] + WINDOW_RADIUS, grid.width - 1)
    ax.add_patch(
        Rectangle(
            (c0 - 0.5, r0 - 0.5),
            c1 - c0 + 1,
            r1 - r0 + 1,
            fill=False,
            edgecolor=OFF if outage else WINDOW,
            linewidth=2.2,
            linestyle="--" if outage else "-",
            zorder=6,
        )
    )
    if outage:
        ax.text(
            (c0 + c1) / 2,
            r0 - 0.7,
            "SENSOR OFF",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=OFF,
            zorder=7,
        )


def render_frame(
    grid: GridMap,
    robot: Cell,
    goal: Cell,
    workers: Sequence[Cell],
    obs: dict[str, np.ndarray],
    scores: np.ndarray | None = None,
    title: str | None = None,
    dpi: int = 100,
    collided: bool | None = None,
) -> np.ndarray:
    """An RGB ``uint8`` image of shape ``(height, width, 3)``; deterministic for the same input.

    ``collided`` rings the robot in red. Left as None, it is inferred from the robot
    sharing a worker's cell, which misses a swap collision (SPEC §2.4): pass the
    episode's outcome when it is known.
    """
    if collided is None:
        collided = tuple(robot) in {tuple(w) for w in workers}
    outage = not obs["scalars"][Scalar.VALID] > 0.5
    n_panels = 2 if scores is None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(3.2 * n_panels, 3.6), dpi=dpi)
    try:
        world, view = axes[0], axes[1]
        _map_panel(world, grid, "Warehouse")
        for r, c in workers:
            world.add_patch(plt.Circle((c, r), 0.38, color=WORKER, zorder=4))
        _robot_and_goal(world, robot, goal)
        if collided:  # ring the robot's cell
            world.add_patch(
                plt.Circle((robot[1], robot[0]), 0.62, fill=False, color=OFF, lw=2.5, zorder=6)
            )
        _window(world, grid, robot, outage)

        planes = obs["grid"]
        code = np.full((grid.height, grid.width), 3)  # not observed
        code[planes[Channel.SEEN_EMPTY] > 0.5] = 1
        code[planes[Channel.SEEN_WORKER] > 0.5] = 2
        code[np.asarray(grid.blocked)] = 0
        view.imshow(code, cmap=ListedColormap(VIEW_COLORS), vmin=0, vmax=3, interpolation="nearest")
        view.set_title("What the robot sees", fontsize=9, color=INK, loc="left")
        view.set_xticks([])
        view.set_yticks([])
        for spine in view.spines.values():
            spine.set_visible(False)
        _robot_and_goal(view, robot, goal)
        _window(view, grid, robot, outage)

        if scores is not None:
            panel = axes[2]
            masked = np.ma.masked_where(np.asarray(grid.blocked), scores)
            panel.imshow(np.asarray(grid.blocked, dtype=float), cmap=ListedColormap([FREE, SHELF]))
            panel.imshow(masked, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            panel.set_title("Predicted occupancy", fontsize=9, color=INK, loc="left")
            panel.set_xticks([])
            panel.set_yticks([])
            for spine in panel.spines.values():
                spine.set_visible(False)
            _robot_and_goal(panel, robot, goal)

        legend = (
            "orange: worker   blue: robot   green: goal   grey cells (right): "
            "white seen empty, dark seen worker, light not observed"
        )
        fig.text(0.01, 0.015, legend, fontsize=6.5, color=MUTED)
        if title:
            fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.05, 1, 0.95 if title else 1))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    finally:
        plt.close(fig)
