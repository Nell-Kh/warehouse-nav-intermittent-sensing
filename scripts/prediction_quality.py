"""Prediction quality on fixed freeze-heuristic replays (ENV-10, SPEC §6.2).

    python scripts/prediction_quality.py   # writes results/prediction/*

Every predictor reads the identical observation sequence. The planner's tracker and
the method-3 checkpoints are added to PREDICTORS once they exist; until then the
reference predictors show the pipeline end to end.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whnav.env.scenarios import ScenarioConfig, generate_split, load_scenarios  # noqa: E402
from whnav.eval.prediction import (  # noqa: E402
    GROUPS,
    LastSeenPredictor,
    RandomPredictor,
    make_replays,
    precision_recall_curve,
    prediction_metrics,
    replay_selection,
    score_predictor,
)

PREDICTORS = {  # name -> factory(StaticInfo) -> OccupancyPredictor
    "last-seen memory": LastSeenPredictor,
    "random scores": RandomPredictor,
}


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
    args = parser.parse_args()

    replays = make_replays(replay_selection(test_scenarios(args), n_bases=args.bases))
    print(f"{len(replays)} replays, {sum(len(r.trace.steps) for r in replays)} steps")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, data = [], {}
    for name, factory in PREDICTORS.items():
        data[name] = score_predictor(factory, replays)
        for group, m in prediction_metrics(data[name]).items():
            rows.append({"predictor": name, "group": group, **m})
            print(f"{name:18s} {group:15s} AP {m['ap']:.3f}  AUROC {m['auroc']:.3f}")
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, len(GROUPS), figsize=(11, 3.6), sharey=True)
    for ax, group in zip(axes, GROUPS, strict=True):
        for name in PREDICTORS:
            precision, recall, _ = precision_recall_curve(*data[name].group(group))
            ax.step(recall, precision, where="post", label=name, linewidth=1.8)
        ax.set_title(group.replace("_", " "), loc="left", fontsize=10)
        ax.set_xlabel("recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("precision")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=160)


if __name__ == "__main__":
    main()
