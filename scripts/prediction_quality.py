"""Prediction quality on fixed freeze-heuristic replays (ENV-10, SPEC §6.2).

    python scripts/prediction_quality.py   # writes results/prediction/*

Every predictor reads the identical observation sequence: the planner's belief
tracker, each of the five method-3 checkpoints from the manifest, and two references
(last-seen memory and random scores). Method 3 is reported per seed and as the mean
over seeds.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from whnav.env.scenarios import ScenarioConfig, generate_split, load_scenarios  # noqa: E402
from whnav.eval.prediction import (  # noqa: E402
    GROUPS,
    LastSeenPredictor,
    RandomPredictor,
    TrackerPredictor,
    make_replays,
    precision_recall_curve,
    prediction_metrics,
    replay_selection,
    score_predictor,
)
from whnav.planners.motion_planner import (  # noqa: E402
    MotionPredictingPlanner,
    load_motion_planner_config,
)
from whnav.planners.tracker import load_tracker_config  # noqa: E402

COLORS = {
    "planner tracker": "#2b6cb0",
    "method 3": "#c05621",
    "last-seen memory": "#718096",
    "random scores": "#a0aec0",
}


def predictors(args) -> dict[str, object]:
    """name -> factory(StaticInfo) -> OccupancyPredictor, in plotting order."""
    out = {"planner tracker": partial(TrackerPredictor, config=load_tracker_config(args.tracker))}
    if not args.no_method3:
        from whnav.agents.checkpoints import occupancy_predictor_factory

        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["checkpoints"]
        for entry in sorted(entries, key=lambda e: e["seed"]):
            if entry["method"] == "rppo_aux":
                path = Path(args.checkpoints) / entry["file_name"]
                out[f"method 3 seed {entry['seed']}"] = occupancy_predictor_factory(path)
    out["last-seen memory"] = LastSeenPredictor
    out["random scores"] = RandomPredictor
    return out


def test_scenarios(args):
    try:
        return load_scenarios("test", directory=args.scenarios, hashes=args.hashes)
    except FileNotFoundError:
        return generate_split(ScenarioConfig.load(args.config), "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/scenarios.json")
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--hashes", default="configs/scenario_hashes.json")
    parser.add_argument("--bases", type=int, default=50, help="test bases replayed (x6 conditions)")
    parser.add_argument("--out", default="results/prediction")
    parser.add_argument("--tracker", default="configs/planner_tracker.json")
    parser.add_argument("--manifest", default="configs/checkpoints_manifest.json")
    parser.add_argument("--checkpoints", default="checkpoints/selected")
    parser.add_argument("--no-method3", action="store_true", help="skip the checkpoints")
    parser.add_argument("--planner", default="configs/motion_planner.json")
    parser.add_argument(
        "--skip-own", action="store_true", help="skip the secondary own-trajectory metrics"
    )
    args = parser.parse_args()

    scenarios = replay_selection(test_scenarios(args), n_bases=args.bases)
    replays = make_replays(scenarios)
    print(f"{len(replays)} replays, {sum(len(r.trace.steps) for r in replays)} steps")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, data = [], {}
    for name, factory in predictors(args).items():
        data[name] = score_predictor(factory, replays)
        for group, m in prediction_metrics(data[name]).items():
            rows.append({"predictor": name, "group": group, **m})
            print(f"{name:18s} {group:15s} AP {m['ap']:.3f}  AUROC {m['auroc']:.3f}", flush=True)
    seeds = [r for r in rows if r["predictor"].startswith("method 3 seed")]
    for group in GROUPS:
        group_rows = [r for r in seeds if r["group"] == group]
        if group_rows:
            mean = {k: float(np.mean([r[k] for r in group_rows])) for k in ("ap", "auroc")}
            sd = {f"{k}_sd": float(np.std([r[k] for r in group_rows], ddof=1)) for k in mean}
            rows.append(
                {
                    "predictor": "method 3 mean of seeds",
                    "group": group,
                    "n_cells": group_rows[0]["n_cells"],
                    "positive_share": group_rows[0]["positive_share"],
                    **mean,
                    **sd,
                }
            )
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, len(GROUPS), figsize=(11, 3.6), sharey=True)
    for ax, group in zip(axes, GROUPS, strict=True):
        labelled = set()
        for name in data:
            family = "method 3" if name.startswith("method 3") else name
            precision, recall, _ = precision_recall_curve(*data[name].group(group))
            ax.step(
                recall,
                precision,
                where="post",
                color=COLORS[family],
                linewidth=1.0 if family == "method 3" else 1.8,
                label=None
                if family in labelled
                else ("method 3 (5 seeds)" if family == "method 3" else family),
            )
            labelled.add(family)
        ax.set_title(group.replace("_", " "), loc="left", fontsize=10)
        ax.set_xlabel("recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("precision")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=160)
    plt.close(fig)

    if not args.skip_own:
        own_trajectories(args, scenarios, out)


def own_trajectories(args, scenarios, out: Path) -> None:
    """Secondary (SPEC §6.2): each predictor scored on its own method's trajectories.

    The tracker on the motion planner's episodes; each method-3 seed on its own episodes,
    sampled with the seed the final evaluation uses.
    """
    tracker = load_tracker_config(args.tracker)
    planner = partial(MotionPredictingPlanner, load_motion_planner_config(args.planner), tracker)
    runs = [
        (
            "planner tracker",
            planner,
            "motion_planner",
            -1,
            partial(TrackerPredictor, config=tracker),
        )
    ]
    if not args.no_method3:
        from whnav.agents.checkpoints import load_controller, occupancy_predictor_factory

        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["checkpoints"]
        for entry in sorted(entries, key=lambda e: e["seed"]):
            if entry["method"] == "rppo_aux":
                path = Path(args.checkpoints) / entry["file_name"]
                policy = load_controller(path, threads=1)
                runs.append(
                    (
                        f"method 3 seed {entry['seed']}",
                        lambda policy=policy: policy,
                        "rppo_aux",
                        entry["seed"],
                        occupancy_predictor_factory(path),
                    )
                )
    rows = []
    for name, make_controller, method, seed, factory in runs:
        replays = make_replays(scenarios, make_controller, method=method, train_seed=seed)
        for group, m in prediction_metrics(score_predictor(factory, replays)).items():
            rows.append({"predictor": name, "group": group, **m})
            print(
                f"own {name:18s} {group:15s} AP {m['ap']:.3f}  AUROC {m['auroc']:.3f}", flush=True
            )
    with open(out / "metrics_own_trajectories.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
