"""Choose the motion planner's horizon and risk weight on the locked validation split."""

import argparse
from collections import Counter
from functools import partial
from itertools import product

from whnav.env.scenarios import load_scenarios
from whnav.eval.runner import evaluate
from whnav.planners.motion_planner import MotionPlannerConfig, MotionPredictingPlanner
from whnav.planners.tracker import load_tracker_config

HORIZONS = (3, 5, 8)
RISK_WEIGHTS = (0.5, 1.0, 2.0, 4.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    scenarios = load_scenarios(
        "val", directory=args.scenarios, hashes="configs/scenario_hashes.json"
    )
    tracker_config = load_tracker_config("configs/planner_tracker.json")

    print(f"Validation scenarios per configuration: {len(scenarios)}", flush=True)
    candidates = []
    for horizon, weight in product(HORIZONS, RISK_WEIGHTS):
        config = MotionPlannerConfig(horizon, weight)
        factory = partial(MotionPredictingPlanner, config, tracker_config)
        episodes = evaluate(
            factory, scenarios, method=MotionPredictingPlanner.name, n_jobs=args.jobs
        )
        outcomes = Counter(episode.outcome for episode in episodes)
        print(
            f"H={horizon} w={weight:g}: {outcomes['success']} success, "
            f"{outcomes['collision']} collision, {outcomes['deadline']} deadline",
            flush=True,
        )
        candidates.append((-outcomes["success"], outcomes["collision"], horizon, weight))

    # Maximize success; then favor fewer collisions, shorter horizons and smaller weights.
    _, _, horizon, weight = min(candidates)
    print(f"Selected H={horizon}, w={weight:g}")


if __name__ == "__main__":
    main()
