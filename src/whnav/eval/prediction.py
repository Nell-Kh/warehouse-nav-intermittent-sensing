"""Prediction quality on fixed observation replays (ENV-10, SPEC §6.2).

The freeze-heuristic robot is replayed on held-out test scenarios once; every
occupancy predictor (the planner's tracker, each method-3 checkpoint) then reads
the identical observation sequence through ``observe()``, and its 9x9 scores
after each step are compared with the simulator's ground truth on the cells the
robot cannot currently see (``aux_target``, the target method 3 trains on).

Average precision and AUROC are written with numpy (scikit-learn is not a
dependency). Both depend only on how the scores rank the cells, so they do not
require calibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from whnav.agents.aux_target import AUX_SIZE, aux_target
from whnav.env.observation import Channel, Scalar
from whnav.env.scenario import Scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import Controller, OccupancyPredictor, StaticInfo
from whnav.eval.runner import EpisodeTrace, run_episode
from whnav.planners.references import FreezeHeuristic
from whnav.planners.tracker import BeliefTracker, TrackerConfig

GROUPS = ("all", "sensor_off", "outside_window")


# --- metrics ---


def _check(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    if labels.all() or not labels.any():
        raise ValueError("need at least one positive and one negative label")
    return scores, labels


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: Mann-Whitney U / (n_pos * n_neg), ties at average rank."""
    scores, labels = _check(scores, labels)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # average rank (1-based) over each run of tied scores
    starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])
    ends = np.r_[starts[1:], len(scores)]
    for s, e in zip(starts, ends, strict=True):
        ranks[order[s:e]] = (s + 1 + e) / 2
    n_pos, n_neg = labels.sum(), (~labels).sum()
    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def precision_recall_curve(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at each distinct score threshold, highest score first.

    Tied cells cross the threshold together, so ties are never split.
    """
    scores, labels = _check(scores, labels)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    last_of_run = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y)[last_of_run]
    predicted = (np.flatnonzero(last_of_run) + 1).astype(float)
    return tp / predicted, tp / labels.sum(), s[last_of_run]


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """AP = sum over descending distinct scores of (R_n - R_(n-1)) * P_n."""
    precision, recall, _ = precision_recall_curve(scores, labels)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# --- replays ---


def static_info(scenario: Scenario, train_seed: int = -1) -> StaticInfo:
    """The StaticInfo the runner gives a controller on this scenario."""
    seed_bytes = sha256(f"{train_seed}:{scenario.scenario_id}".encode()).digest()[:8]
    return StaticInfo(
        scenario.grid,
        scenario.start,
        scenario.goal,
        scenario.horizon,
        episode_seed=int.from_bytes(seed_bytes, "big"),
    )


@dataclass(frozen=True)
class Replay:
    scenario: Scenario
    trace: EpisodeTrace


def make_replays(
    scenarios: Sequence[Scenario],
    make_controller: Callable[[], Controller] = FreezeHeuristic,
    *,
    method: str = "freeze",
    train_seed: int = -1,
) -> list[Replay]:
    """One recorded trajectory per scenario. By default the freeze-heuristic robot, a
    neutral deterministic trajectory (the primary comparison); pass a method's own
    controller for the secondary comparison on its own trajectories (SPEC §6.2)."""
    env = WarehouseEnv(list(scenarios))
    return [
        Replay(
            sc,
            run_episode(
                env, make_controller(), sc, method=method, train_seed=train_seed, record=True
            )[1],
        )
        for sc in scenarios
    ]


def replay_selection(scenarios: Sequence[Scenario], n_bases: int = 50) -> list[Scenario]:
    """Test scenarios balanced over conditions: bases 0..n_bases-1, each under every outage
    condition at one p, cycling through the p grid."""
    p_grid = sorted({sc.p for sc in scenarios})
    picked = [
        sc for sc in scenarios if sc.base_id < n_bases and sc.p == p_grid[sc.base_id % len(p_grid)]
    ]
    return sorted(picked, key=lambda sc: (sc.base_id, sc.pattern, sc.d))


# --- scoring a predictor ---


@dataclass(frozen=True)
class PredictionData:
    """Every masked cell of every replay step: the predictor's score, the label, the group."""

    scores: np.ndarray
    labels: np.ndarray
    sensor_off: np.ndarray  # True: the cell is hidden because the sensor is off

    def group(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name == "all":
            keep = np.ones(len(self.labels), dtype=bool)
        elif name == "sensor_off":
            keep = self.sensor_off
        elif name == "outside_window":
            keep = ~self.sensor_off
        else:
            raise ValueError(f"unknown group {name!r}")
        return self.scores[keep], self.labels[keep]


PredictorFactory = Callable[[StaticInfo], OccupancyPredictor]


def score_predictor(make_predictor: PredictorFactory, replays: Sequence[Replay]) -> PredictionData:
    """Feed each replay's observations in order to a fresh predictor and collect its scores."""
    scores, labels, off = [], [], []
    for replay in replays:
        predictor = make_predictor(static_info(replay.scenario))
        for step in replay.trace.steps:
            predictor.observe(step.observation)
            predicted = np.asarray(predictor.last_occupancy_scores(), dtype=float)
            if predicted.shape != (AUX_SIZE, AUX_SIZE):
                raise ValueError(f"expected {AUX_SIZE}x{AUX_SIZE} scores, got {predicted.shape}")
            target, mask = aux_target(
                replay.scenario.grid, step.robot, step.worker_positions, step.outage
            )
            if not np.all(np.isfinite(predicted[mask])):
                raise ValueError(f"{replay.scenario.scenario_id}: no score for a target cell")
            scores.append(predicted[mask])
            labels.append(target[mask] > 0.5)
            off.append(np.full(int(mask.sum()), step.outage))
    return PredictionData(np.concatenate(scores), np.concatenate(labels), np.concatenate(off))


def prediction_metrics(data: PredictionData) -> dict[str, dict[str, float]]:
    """AP and AUROC for all hidden cells, and split by why they are hidden."""
    out = {}
    for name in GROUPS:
        scores, labels = data.group(name)
        out[name] = {
            "n_cells": int(len(labels)),
            "positive_share": float(labels.mean()) if len(labels) else float("nan"),
            "ap": average_precision(scores, labels),
            "auroc": auroc(scores, labels),
        }
    return out


# --- reference predictors ---


def _crop(full: np.ndarray, robot: tuple[int, int]) -> np.ndarray:
    """The 9x9 window of a full-map array centred on the robot, NaN off the map."""
    radius = AUX_SIZE // 2
    height, width = full.shape
    out = np.full((AUX_SIZE, AUX_SIZE), np.nan)
    for i in range(AUX_SIZE):
        for j in range(AUX_SIZE):
            r, c = robot[0] + i - radius, robot[1] + j - radius
            if 0 <= r < height and 0 <= c < width:
                out[i, j] = full[r, c]
    return out


def _robot_cell(obs: dict[str, np.ndarray]) -> tuple[int, int]:
    r, c = np.argwhere(obs["grid"][Channel.ROBOT] > 0.5)[0]
    return int(r), int(c)


class LastSeenPredictor:
    """The memory last-seen A* plans with, as scores: a cell where a worker was last
    seen scores 1 / (1 + steps since it was seen); every other cell scores 0.

    A reference for the comparison, not a method: it predicts no motion.
    """

    def __init__(self, static: StaticInfo) -> None:
        self._age = np.full((static.grid.height, static.grid.width), np.inf)
        self._robot = static.start

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        self._age += 1
        if obs["scalars"][Scalar.VALID] > 0.5:
            self._age[obs["grid"][Channel.SEEN_WORKER] > 0.5] = 0
            self._age[obs["grid"][Channel.SEEN_EMPTY] > 0.5] = np.inf
        self._robot = _robot_cell(obs)

    def last_occupancy_scores(self) -> np.ndarray:
        return _crop(1.0 / (1.0 + self._age), self._robot)


class TrackerPredictor:
    """The motion planner's belief tracker (EVAL-6) as an occupancy predictor.

    Built the way the planner builds it at reset (same config, same episode seed),
    so its scores are the planner's current occupancy belief around the robot.
    """

    def __init__(self, static: StaticInfo, config: TrackerConfig) -> None:
        self._tracker = BeliefTracker(static.grid, config, seed=static.episode_seed or 0)
        self._robot = static.start

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        self._tracker.observe(obs)
        self._robot = _robot_cell(obs)

    def last_occupancy_scores(self) -> np.ndarray:
        return _crop(self._tracker.occupancy_now(), self._robot)


class RandomPredictor:
    """Uniform random scores: AUROC about 0.5, AP about the share of occupied cells."""

    def __init__(self, static: StaticInfo, seed: int = 0) -> None:
        self._rng = np.random.default_rng([seed, static.episode_seed % 2**32])

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        self._scores = self._rng.random((AUX_SIZE, AUX_SIZE))

    def last_occupancy_scores(self) -> np.ndarray:
        return self._scores
