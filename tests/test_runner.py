from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import CutoffEnv, FakeEnv

from whnav.env.grid import Action
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo
from whnav.eval.results import episode_results_path, read_rows, write_rows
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


class SeededController(EastController):
    """Choose between moving and waiting using only the episode seed."""

    def reset(self, static: StaticInfo) -> None:
        """Start an independent random stream for the current scenario."""
        super().reset(static)
        assert static.episode_seed is not None
        self.rng = np.random.default_rng(static.episode_seed)

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        """Draw the next move from the seeded stream."""
        return Action.E if self.rng.random() < 0.5 else Action.WAIT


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
    """Send simulator info only to privileged A* and give both the same seed."""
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


def test_privileged_info_cannot_be_requested_for_a_regular_method() -> None:
    scenario = corridor()
    controller = EastController(privileged=True)
    with pytest.raises(ValueError, match="only the privileged"):
        run_episode(FakeEnv(), controller, scenario, method="planner")


def test_episode_seed_depends_on_scenario_and_training_seed() -> None:
    """Replays share a seed while different scenarios or training seeds get their own."""
    controller = EastController()
    seeds = []
    for scenario_id, train_seed in (("a", 7), ("a", 7), ("a", 8), ("b", 7)):
        run_episode(
            FakeEnv(), controller, corridor(scenario_id), method="lastseen", train_seed=train_seed
        )
        seeds.append(controller.static.episode_seed)

    assert None not in seeds
    assert seeds[0] == seeds[1]
    assert len({seeds[0], seeds[2], seeds[3]}) == 3


def test_artificial_cutoff_is_not_recorded_as_an_episode_outcome() -> None:
    with pytest.raises(ValueError, match="without a terminal outcome"):
        run_episode(CutoffEnv(), EastController(), corridor(), method="lastseen")


def test_runner_records_real_episode_and_actions(tmp_path: Path) -> None:
    """Check the return and align replay inputs with their action and outage."""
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
    """Changing worker count preserves scenario order and seeded decisions."""
    ids = ["third", "first", "second"]
    scenarios = [corridor(scenario_id) for scenario_id in ids]
    serial = evaluate(SeededController, scenarios, method="lastseen", train_seed=7)
    parallel = evaluate(SeededController, scenarios, method="lastseen", train_seed=7, n_jobs=2)

    assert [row.scenario_id for row in parallel] == ids
    assert all(row.wall_clock_s > 0 for row in serial + parallel)
    assert [replace(row, wall_clock_s=0) for row in serial] == [
        replace(row, wall_clock_s=0) for row in parallel
    ]


def test_evaluated_episodes_round_trip_in_standard_results_layout(tmp_path: Path) -> None:
    """Save a real runner result in its split, method and seed CSV."""
    rows = evaluate(EastController, [corridor()], method="lastseen")
    row = rows[0]
    path = episode_results_path(row.split, row.method, row.train_seed, root=tmp_path / "results")
    assert path == tmp_path / "results" / "dev" / "lastseen_seed-1.csv"
    write_rows(rows, path)

    loaded = read_rows(path).iloc[0]
    assert loaded["scenario_id"] == row.scenario_id
    assert loaded["outcome"] == "success"
    assert loaded["return"] == 0.75
