"""Environment figures for the report (ENV-8), from development scenarios only.

    python scripts/make_env_figures.py    # writes report/figures/*.png

- env_frames.png: one episode of last-seen A*, the step before an outage (a worker
  in the window) and the first step of the outage (the window goes dark).
- outage_schedules.png: the same missing fraction f spread as scattered drops or
  as outages of each length in the d grid.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from whnav.env.observation import Channel  # noqa: E402
from whnav.env.outages import outage_schedule  # noqa: E402
from whnav.env.render import OFF, render_frame  # noqa: E402
from whnav.env.scenarios import ScenarioConfig, make_base, make_scenario_from_base  # noqa: E402
from whnav.env.warehouse_env import WarehouseEnv  # noqa: E402
from whnav.eval.runner import run_episode  # noqa: E402
from whnav.planners.references import LastSeenAStar  # noqa: E402

INK, MUTED, VALID = "#191919", "#666666", "#e5e5e5"


def outage_moment(config: ScenarioConfig, d: int = 8):
    """The first dev scenario where a worker is in view right before a d-step outage."""
    for base_id in range(config.splits["dev"].n_bases):
        sc = make_scenario_from_base(
            config, make_base(config, "dev", base_id), 0.7, "consecutive", d
        )
        _, trace = run_episode(
            WarehouseEnv([sc]), LastSeenAStar(), sc, method="lastseen", record=True
        )
        for t in range(len(trace.steps) - 1):
            before, after = trace.steps[t], trace.steps[t + 1]
            seen = before.observation["grid"][Channel.SEEN_WORKER].any()
            if not before.outage and after.outage and seen:
                return sc, t, before, after
    raise RuntimeError("no dev scenario shows a worker right before an outage")


def env_frames(config: ScenarioConfig, out: Path) -> None:
    sc, t, before, after = outage_moment(config)
    frames = [
        render_frame(
            sc.grid,
            step.robot,
            sc.goal,
            step.worker_positions,
            step.observation,
            title=f"{sc.scenario_id}   t = {t + i}: sensor {'off' if step.outage else 'on'}",
        )
        for i, step in enumerate((before, after))
    ]
    plt.imsave(out / "env_frames.png", np.concatenate(frames, axis=0))


def outage_schedules(config: ScenarioConfig, out: Path, horizon: int = 40, seed: int = 0) -> None:
    rows = [("scattered", 1)] + [(f"d = {d}", d) for d in config.d_grid]
    schedules = [
        outage_schedule(horizon, config.f, d, np.random.default_rng([seed, d])) for _, d in rows
    ]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 0.9))
    ax.imshow(
        np.array(schedules, dtype=float),
        cmap=ListedColormap([VALID, OFF]),
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], color=INK, fontsize=9)
    ax.set_xticks(range(0, horizon + 1, 5))
    ax.set_xticks(np.arange(-0.5, horizon, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("step of a 40-step episode (red: sensor off)", color=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    shares = ", ".join(f"{s.mean():.2f}" for s in schedules)
    ax.set_title(
        f"Same expected missing fraction f = {config.f}, different outage lengths "
        f"(realized in this draw: {shares})",
        loc="left",
        fontsize=9,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "outage_schedules.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/scenarios.json")
    parser.add_argument("--out", default="report/figures")
    args = parser.parse_args()
    config = ScenarioConfig.load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_frames(config, out)
    outage_schedules(config, out)


if __name__ == "__main__":
    main()
