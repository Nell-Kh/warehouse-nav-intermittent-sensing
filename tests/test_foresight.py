"""Perfect-foresight check used by the calibration pilot (SPEC §9)."""

import dataclasses
from pathlib import Path

from whnav.env.grid import Action
from whnav.env.scenario import make_scenario
from whnav.env.scenarios import ScenarioConfig, make_base, make_scenario_from_base
from whnav.env.warehouse_env import WarehouseEnv
from whnav.env.workers import Heading, WorkerState
from whnav.planners.foresight import foresight_plan, foresight_success, worker_trajectory

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")
DEV = [
    make_scenario_from_base(CONFIG, make_base(CONFIG, "dev", i), p, "none", 0)
    for i in range(10)
    for p in CONFIG.p_grid
]


def replay(scenario, actions):
    env = WarehouseEnv([scenario])
    _, info = env.reset(options={"scenario": scenario})
    for a in actions:
        _, _, terminated, _, info = env.step(int(a))
        if terminated:
            break
    return info


def test_the_plan_succeeds_in_the_env():
    """The env's collision rules and the search's agree: every plan found really succeeds."""
    for sc in DEV:
        plan = foresight_plan(sc)
        assert plan is not None
        info = replay(sc, plan)
        assert info["outcome"] == "success"
        assert info["t"] == len(plan) <= sc.horizon


def test_the_trajectory_is_the_envs():
    sc = DEV[0]
    env = WarehouseEnv([sc])
    _, info = env.reset(options={"scenario": sc})
    seen = [info["worker_positions"]]
    while True:
        _, _, terminated, _, info = env.step(int(Action.WAIT))
        seen.append(info["worker_positions"])
        if terminated:
            break
    assert [list(map(tuple, s)) for s in seen] == worker_trajectory(sc)[: len(seen)]


def test_without_workers_the_plan_is_a_shortest_path():
    for sc in DEV[::4]:
        empty = dataclasses.replace(sc, workers=())
        assert len(foresight_plan(empty)) == sc.shortest_path


def test_an_unavoidable_collision_has_no_plan():
    # A dead-end corridor with a worker walking straight at the robot: no escape.
    corridor = ["######", "#....#", "######"]
    worker = WorkerState((1, 3), Heading.W)
    sc = make_scenario(corridor, (1, 1), (1, 4), [worker], p=1.0)
    assert not foresight_success(sc)
    # On a loop the robot can take the other side and get past.
    loop = ["#######", "#.....#", "#.###.#", "#.....#", "#######"]
    sc = make_scenario(loop, (1, 1), (1, 5), [WorkerState((1, 4), Heading.W)], p=1.0)
    plan = foresight_plan(sc)
    assert plan is not None and replay(sc, plan)["outcome"] == "success"
    # Going straight east would meet the worker head-on.
    assert replay(sc, [Action.E] * 4)["outcome"] == "collision"
