"""Calibration pilot (ENV-7, SPEC §9): development scenarios only, no training.

Density: with no outages, success of privileged A*, last-seen A* and the
perfect-foresight check for each worker count. Durations: at the chosen worker
count, success of last-seen A* and the freeze heuristic for each f and every d
the shortest episode allows. Every setting runs on the same ``n_bases`` dev bases
under every p of the grid.

    python scripts/pilot.py            # writes docs/pilot/*.csv and docs/pilot/pilot.png
"""

import argparse
import csv
import dataclasses
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from whnav.env.grid import deadline
from whnav.env.outages import is_feasible
from whnav.env.scenarios import ScenarioConfig, make_base, make_scenario_from_base
from whnav.eval.runner import evaluate
from whnav.planners.foresight import foresight_success
from whnav.planners.references import FreezeHeuristic, LastSeenAStar, PrivilegedAStar

OUTCOMES = ("success", "collision", "deadline")


def dev_config(config: ScenarioConfig, n_bases: int, **changes) -> ScenarioConfig:
    splits = dict(config.splits)
    splits["dev"] = dataclasses.replace(splits["dev"], n_bases=n_bases)
    return dataclasses.replace(config, splits=splits, **changes)


def rates(outcomes: list[str]) -> dict[str, float]:
    return {o: round(float(np.mean([x == o for x in outcomes])), 4) for o in OUTCOMES}


def run(make, scenarios, jobs):
    results = evaluate(make, scenarios, method=make.name, n_jobs=jobs)
    by_p = defaultdict(list)
    for r in results:
        by_p[r.p].append(r.outcome)
    return by_p


def density(config, settings, jobs):
    rows = []
    for n in settings["density"]["worker_counts"]:
        cfg = dev_config(config, settings["n_bases"], n_workers=n)
        bases = [make_base(cfg, "dev", i) for i in range(settings["n_bases"])]
        scenarios = [
            make_scenario_from_base(cfg, b, p, "none", 0) for b in bases for p in cfg.p_grid
        ]
        results = {m.name: run(m, scenarios, jobs) for m in (PrivilegedAStar, LastSeenAStar)}
        foresight = defaultdict(list)
        for sc in scenarios:
            foresight[sc.p].append("success" if foresight_success(sc) else "collision")
        results["foresight"] = foresight
        for method, by_p in results.items():
            for p in cfg.p_grid:
                rows.append(
                    {"n_workers": n, "method": method, "p": p, "n": len(by_p[p]), **rates(by_p[p])}
                )
        print(f"density: {n} workers done", flush=True)
    return rows


def durations(config, settings, jobs):
    s = settings["durations"]
    shortest = deadline(config.min_distance)
    rows = []
    for f in s["f_grid"]:
        # d_grid only feeds the config check; the pilot passes each d itself
        cfg = dev_config(config, settings["n_bases"], n_workers=s["n_workers"], f=f, d_grid=(2,))
        bases = [make_base(cfg, "dev", i) for i in range(settings["n_bases"])]
        conditions = [("none", 0)] + [
            ("scattered" if d == 1 else "consecutive", d)
            for d in range(1, s["d_max"] + 1)
            if is_feasible(shortest, f, d)
        ]
        for pattern, d in conditions:
            scenarios = [
                make_scenario_from_base(cfg, b, p, pattern, d) for b in bases for p in cfg.p_grid
            ]
            for make in (LastSeenAStar, FreezeHeuristic):
                by_p = run(make, scenarios, jobs)
                outcomes = [o for p in cfg.p_grid for o in by_p[p]]
                rows.append(
                    {
                        "f": f,
                        "pattern": pattern,
                        "d": d,
                        "method": make.name,
                        "n": len(outcomes),
                        **rates(outcomes),
                    }
                )
        print(f"durations: f={f} done", flush=True)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/scenarios.json")
    parser.add_argument("--pilot", default="configs/pilot.json")
    parser.add_argument("--out", default="docs/pilot")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    config = ScenarioConfig.load(args.config)
    settings = json.loads(Path(args.pilot).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(density(config, settings, args.jobs), out / "density.csv")
    write_csv(durations(config, settings, args.jobs), out / "durations.csv")
    from plot_pilot import plot

    plot(out)


if __name__ == "__main__":
    main()
