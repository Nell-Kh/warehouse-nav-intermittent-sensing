"""Exercise the motion planner through the controller and replay interfaces."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from whnav.env.grid import Action
from whnav.env.observation import encode_observation
from whnav.env.rules import Outcome
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.env.workers import Heading, WorkerState
from whnav.eval.prediction import make_replays, score_predictor, static_info
from whnav.eval.runner import EpisodeTrace, run_episode
from whnav.planners.motion_planner import (
    MotionPlannerConfig,
    MotionPredictingPlanner,
    load_motion_planner_config,
)
from whnav.planners.tracker import BeliefTracker, TrackerConfig


def _planner(n_workers: int, *, horizon: int = 5, weight: float = 2.0) -> MotionPredictingPlanner:
    config = MotionPlannerConfig(horizon, weight)
    tracker = TrackerConfig(n_workers, p_hat=1.0, n_particles=300, mismatch_probability=0.001)
    return MotionPredictingPlanner(config, tracker)


def _actions(trace: EpisodeTrace) -> list[Action]:
    return [Action(step.action) for step in trace.steps]


def _observation(scenario: Scenario, index: int = 0) -> dict[str, np.ndarray]:
    return encode_observation(
        scenario.grid, scenario.start, scenario.goal, [], np.array(scenario.schedule), index
    )


def test_empty_map_is_crossed_in_the_static_shortest_path_length() -> None:
    scenario = make_scenario(
        ["#######", "#..#..#", "#..#..#", "#.....#", "#######"], (1, 1), (1, 5)
    )
    with closing(WarehouseEnv([scenario])) as env:
        result = run_episode(env, _planner(0, horizon=3), scenario, method="planner")
    assert result.outcome == Outcome.SUCCESS.value
    assert result.steps == scenario.shortest_path


def test_planner_avoids_oncoming_worker_and_repeats_the_same_actions() -> None:
    scenario = make_scenario(
        ["########", "#......#", "####.###", "########"],
        (1, 3),
        (1, 6),
        [WorkerState((1, 6), Heading.W)],
    )
    planner = _planner(1)
    with closing(WarehouseEnv([scenario])) as env:
        result, first = run_episode(env, planner, scenario, method="planner", record=True)
        _, second = run_episode(env, planner, scenario, method="planner", record=True)
    assert result.outcome == Outcome.SUCCESS.value
    assert Action.WAIT in _actions(first) or Action.S in _actions(first)
    assert _actions(first) == _actions(second)


def test_never_moves_into_a_certain_next_worker_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = make_scenario(["....."], (0, 1), (0, 4))
    planner = _planner(0, horizon=1, weight=0.0)
    planner.reset(static_info(scenario))
    forecast = np.zeros((1, 1, 5))
    forecast[0, 0, 2] = 1.0
    monkeypatch.setattr(BeliefTracker, "occupancy_ahead", lambda self, steps: forecast)
    assert planner.act(_observation(scenario)) == Action.WAIT


def test_deadline_feasibility_takes_priority_over_soft_risk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = make_scenario(["....."], (0, 1), (0, 4))
    planner = _planner(0, horizon=1)
    planner.reset(static_info(scenario))
    forecast = np.zeros((1, 1, 5))
    forecast[0, 0, 2] = 0.99
    monkeypatch.setattr(BeliefTracker, "occupancy_ahead", lambda self, steps: forecast)
    assert planner.act(_observation(scenario)) == Action.WAIT
    assert planner.act(_observation(scenario, index=3)) == Action.E


def test_swap_risk_changes_the_action_even_when_the_destination_will_be_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = make_scenario(["....."], (0, 1), (0, 4))
    planner = _planner(0, horizon=1)
    planner.reset(static_info(scenario))
    monkeypatch.setattr(BeliefTracker, "occupancy_now", lambda self: np.array([[0, 0, 1, 0, 0]]))
    assert planner.act(_observation(scenario)) == Action.WAIT


def test_replay_scoring_uses_robot_centered_occupancy() -> None:
    scenario = make_scenario(["........"], (0, 1), (0, 7), [WorkerState((0, 2), Heading.E)])
    planner = _planner(1)
    replay = make_replays([scenario])[0]
    planner.reset(static_info(scenario))
    with pytest.raises(RuntimeError, match="observe a reading"):
        planner.last_occupancy_scores()
    planner.observe(replay.trace.steps[0].observation)
    scores = planner.last_occupancy_scores()
    assert scores.shape == (9, 9)
    assert scores[4, 5] == 1.0
    assert np.isfinite(scores[4, 3:]).all()
    assert np.isnan(scores[:4]).all() and np.isnan(scores[5:]).all()
    assert np.isnan(scores[4, :3]).all()

    def make_predictor(static):
        predictor = _planner(1)
        predictor.reset(static)
        return predictor

    data = score_predictor(make_predictor, [replay])
    assert len(data.scores) > 0
    assert np.isfinite(data.scores).all()


def test_load_motion_planner_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_motion_planner_config(root / "configs/motion_planner.json")
    assert config.prediction_horizon > 0
    assert config.risk_weight > 0
