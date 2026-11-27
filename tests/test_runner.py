from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from fakes import FakeEnv

from whnav.env.grid import Action
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo
from whnav.eval.runner import evaluate, run_episode


class EastController:
    """Always move east and remember the most recent runner inputs."""

    def __init__(self, privileged: bool = False) -> None:
        self.name = "privileged" if privileged else "lastseen"
        self.privileged = privileged

    def reset(self, static: StaticInfo) -> None:
        """Record the scenario setup and forget the previous action's input."""
        self.static = static
        self.info = None

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        """Record the optional ground truth, then choose east."""
        self.info = info
        return Action.E


def corridor(scenario_id: str = "corridor") -> Scenario:
    """An empty corridor with a one-step outage before the first move."""
    return make_scenario(
        ["#####", "#...#", "#####"],
        (1, 1),
        (1, 3),
        pattern="scattered",
        f=0.25,
        schedule=[True, False, False, False],
        scenario_id=scenario_id,
    )


def test_ground_truth_is_only_passed_to_privileged_controller() -> None:
    scenario = corridor()
    ordinary, privileged = EastController(), EastController(privileged=True)
    for controller in (ordinary, privileged):
        result = run_episode(FakeEnv(), controller, scenario, method=controller.name)
        assert result.outcome == "success" and result.steps == 1

    assert ordinary.info is None
    assert privileged.info is not None
    assert privileged.info["worker_positions"] == [(1, 2)]
    assert ordinary.static.episode_seed is not None
    assert ordinary.static.episode_seed == privileged.static.episode_seed


def test_runner_records_real_episode_and_actions(tmp_path: Path) -> None:
    scenario = corridor()
    result, trace = run_episode(
        WarehouseEnv([scenario]), EastController(), scenario, method="lastseen", record=True
    )

    assert (result.outcome, result.steps, result.episode_return) == ("success", 2, 0.75)
    assert result.wall_clock_s > 0
    path = tmp_path / "replay.npz"
    trace.save(path)
    with np.load(path, allow_pickle=False) as replay:
        assert replay["scenario_id"].item() == scenario.scenario_id
        np.testing.assert_array_equal(replay["actions"], [Action.E, Action.E])
        np.testing.assert_array_equal(replay["robot"], [(1, 1), (1, 2)])
        np.testing.assert_array_equal(replay["outage"], [True, False])
        np.testing.assert_array_equal(replay["scalars"][:, 0], [0.0, 1.0])
        assert replay["worker_positions"].shape == (2, 0, 2)


def test_parallel_evaluation_keeps_input_order_and_outcomes() -> None:
    ids = ["third", "first", "second"]
    scenarios = [corridor(scenario_id) for scenario_id in ids]
    serial = evaluate(EastController, scenarios, method="lastseen")
    parallel = evaluate(EastController, scenarios, method="lastseen", n_jobs=2)

    assert [row.scenario_id for row in parallel] == ids
    assert all(row.wall_clock_s > 0 for row in serial + parallel)
    assert [replace(row, wall_clock_s=0) for row in serial] == [
        replace(row, wall_clock_s=0) for row in parallel
    ]
