"""Prediction quality on fixed replays (ENV-10, SPEC §6.2)."""

from pathlib import Path

import numpy as np
import pytest

from whnav.agents.aux_target import AUX_SIZE, aux_target
from whnav.env.scenarios import ScenarioConfig, make_base, make_scenario_from_base
from whnav.eval.prediction import (
    LastSeenPredictor,
    RandomPredictor,
    TrackerPredictor,
    auroc,
    average_precision,
    make_replays,
    precision_recall_curve,
    prediction_metrics,
    replay_selection,
    score_predictor,
    static_info,
)
from whnav.planners.tracker import BeliefTracker, load_tracker_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")
SCENARIOS = [
    make_scenario_from_base(CONFIG, make_base(CONFIG, "test", b), p, pattern, d)
    for b in range(8)
    for p in CONFIG.p_grid
    for pattern, d in CONFIG.conditions()
]
REPLAYS = make_replays(replay_selection(SCENARIOS, n_bases=8))


# --- metrics on hand-computed examples ---


def test_auroc_and_ap_by_hand():
    scores, labels = [0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0]
    # positive-negative pairs ranked correctly: 0.9 > 0.8, 0.9 > 0.6, 0.7 > 0.6 -> 3 of 4
    assert auroc(scores, labels) == pytest.approx(0.75)
    # thresholds: (P=1, R=0.5), (P=0.5, R=0.5), (P=2/3, R=1), (P=0.5, R=1)
    assert average_precision(scores, labels) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_ties_count_half_and_cross_the_threshold_together():
    scores, labels = [0.5, 0.5, 0.1], [1, 0, 0]
    assert auroc(scores, labels) == pytest.approx((0.5 + 1) / 2)
    precision, recall, thresholds = precision_recall_curve(scores, labels)
    assert list(thresholds) == [0.5, 0.1]
    assert list(precision) == pytest.approx([0.5, 1 / 3]) and list(recall) == [1.0, 1.0]
    assert average_precision(scores, labels) == pytest.approx(0.5)


def test_perfect_and_reversed_scores():
    labels = [0, 1, 0, 1, 1]
    perfect = [0.1, 0.9, 0.2, 0.8, 0.7]
    assert auroc(perfect, labels) == 1.0 and average_precision(perfect, labels) == 1.0
    assert auroc([-s for s in perfect], labels) == 0.0


def test_random_scores_give_chance_auroc():
    rng = np.random.default_rng(0)
    labels = rng.random(20000) < 0.1
    scores = rng.random(20000)
    assert auroc(scores, labels) == pytest.approx(0.5, abs=0.02)
    assert average_precision(scores, labels) == pytest.approx(labels.mean(), abs=0.02)


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [1, 1])  # no negative
    with pytest.raises(ValueError):
        auroc([0.1, np.nan], [1, 0])
    with pytest.raises(ValueError):
        average_precision([0.1], [1, 0])


# --- replays ---


def test_replays_are_balanced_and_deterministic():
    picked = replay_selection(SCENARIOS, n_bases=8)
    assert len(picked) == 8 * len(CONFIG.conditions())
    assert {(sc.pattern, sc.d) for sc in picked} == set(CONFIG.conditions())
    assert {sc.p for sc in picked} == set(CONFIG.p_grid)
    again = make_replays(picked)
    for a, b in zip(REPLAYS, again, strict=True):
        assert [s.action for s in a.trace.steps] == [s.action for s in b.trace.steps]


class Oracle:
    """Returns the true occupancy: the test's perfect predictor."""

    def __init__(self, replay):
        self._truth = iter(replay.trace.steps)
        self._replay = replay

    def observe(self, obs):
        step = next(self._truth)
        self._labels, _ = aux_target(
            self._replay.scenario.grid, step.robot, step.worker_positions, step.outage
        )

    def last_occupancy_scores(self):
        return self._labels


def oracle_factory():
    replays = iter(REPLAYS)
    return lambda static: Oracle(next(replays))


def test_the_oracle_scores_one_and_random_scores_half():
    perfect = prediction_metrics(score_predictor(oracle_factory(), REPLAYS))
    for group in perfect.values():
        assert group["ap"] == 1.0 and group["auroc"] == 1.0
    chance = prediction_metrics(score_predictor(RandomPredictor, REPLAYS))
    assert chance["all"]["auroc"] == pytest.approx(0.5, abs=0.05)


def test_groups_split_the_cells():
    data = score_predictor(RandomPredictor, REPLAYS)
    metrics = prediction_metrics(data)
    assert metrics["sensor_off"]["n_cells"] + metrics["outside_window"]["n_cells"] == len(
        data.labels
    )
    assert metrics["sensor_off"]["n_cells"] > 0 and metrics["outside_window"]["n_cells"] > 0


def test_last_seen_memory_is_no_better_than_chance():
    """Workers move every step, so the exact cell a worker was last seen in is usually
    empty by now: last-seen memory ranks hidden cells at chance. The planner and method 3
    have to beat this by predicting motion."""
    metrics = prediction_metrics(score_predictor(LastSeenPredictor, REPLAYS))
    assert metrics["all"]["auroc"] == pytest.approx(0.5, abs=0.05)
    again = prediction_metrics(score_predictor(LastSeenPredictor, REPLAYS))
    assert again == metrics


def test_a_predictor_must_score_every_target_cell():
    class Blind(RandomPredictor):
        def last_occupancy_scores(self):
            return np.full((AUX_SIZE, AUX_SIZE), np.nan)

    with pytest.raises(ValueError, match="no score"):
        score_predictor(Blind, REPLAYS[:1])


# --- the planner's tracker ---

TRACKER = load_tracker_config(ROOT / "configs" / "planner_tracker.json")


def test_tracker_scores_are_the_planner_belief_around_the_robot():
    replay = REPLAYS[0]
    static = static_info(replay.scenario)
    predictor = TrackerPredictor(static, TRACKER)
    tracker = BeliefTracker(static.grid, TRACKER, seed=static.episode_seed)
    for step in replay.trace.steps:
        predictor.observe(step.observation)
        tracker.observe(step.observation)
        scores = predictor.last_occupancy_scores()
        full = tracker.occupancy_now()
        r, c = step.robot
        for i in range(AUX_SIZE):
            for j in range(AUX_SIZE):
                rr, cc = r + i - AUX_SIZE // 2, c + j - AUX_SIZE // 2
                if 0 <= rr < full.shape[0] and 0 <= cc < full.shape[1]:
                    assert scores[i, j] == full[rr, cc]
                else:
                    assert np.isnan(scores[i, j])


def test_tracker_beats_last_seen_memory():
    def make(static):
        return TrackerPredictor(static, TRACKER)

    tracker = prediction_metrics(score_predictor(make, REPLAYS))
    memory = prediction_metrics(score_predictor(LastSeenPredictor, REPLAYS))
    for group in ("all", "sensor_off", "outside_window"):
        assert tracker[group]["auroc"] > memory[group]["auroc"] + 0.15
        assert tracker[group]["ap"] > memory[group]["ap"]
