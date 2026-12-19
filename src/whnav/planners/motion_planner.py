"""Motion-predicting controller with a time-expanded A* search (EVAL-7)."""

from __future__ import annotations

import heapq
import json
from collections import deque
from dataclasses import dataclass
from itertools import count
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from whnav.agents.aux_target import AUX_SIZE
from whnav.env.grid import Action, Cell, GridMap
from whnav.env.observation import Scalar
from whnav.eval.controller import StaticInfo
from whnav.planners.astar import first_action
from whnav.planners.references import robot_cell
from whnav.planners.tracker import BeliefTracker, TrackerConfig

_RISK_EPSILON = 1e-6


@dataclass(frozen=True)
class MotionPlannerConfig:
    """Prediction horizon and weight of the occupancy risk in A*."""

    prediction_horizon: int
    risk_weight: float

    def __post_init__(self) -> None:
        if self.prediction_horizon < 1 or not isfinite(self.risk_weight) or self.risk_weight < 0:
            raise ValueError(
                "planner needs a positive horizon and a finite, nonnegative risk weight"
            )


def load_motion_planner_config(path: str | Path) -> MotionPlannerConfig:
    """Load the planner search settings from JSON."""
    return MotionPlannerConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


class MotionPredictingPlanner:
    """Replan from raw observations and expose the current belief for replay scoring."""

    name = "planner"
    privileged = False

    def __init__(self, config: MotionPlannerConfig, tracker_config: TrackerConfig) -> None:
        self._config = config
        self._tracker_config = tracker_config
        self._static: StaticInfo | None = None
        self._tracker: BeliefTracker | None = None
        self._robot: Cell | None = None

    def reset(self, static: StaticInfo) -> None:
        """Reset the belief and compute static distances and moves for this map."""
        self._static = static
        self._robot = None
        self._tracker = BeliefTracker(
            static.grid, self._tracker_config, seed=static.episode_seed or 0
        )
        self._distances = _distances_from_goal(static.grid, static.goal)
        self._moves = {
            cell: [(first_action([cell, nxt]), nxt) for nxt in static.grid.free_neighbors(cell)]
            + [(Action.WAIT, cell)]
            for cell in self._distances
        }

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        """Update the belief from a single reading without planning a move."""
        if self._tracker is None:
            raise RuntimeError("call reset() before using the planner")
        self._tracker.observe(obs)
        self._robot = robot_cell(obs)

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        """Update the belief and choose the first action of the lowest-cost plan."""
        self.observe(obs)
        assert self._tracker is not None and self._static is not None and self._robot is not None
        steps_left = round(float(obs["scalars"][Scalar.TIME_LEFT]) * self._static.horizon)
        if steps_left <= 0 or self._robot not in self._distances:
            return int(Action.WAIT)
        horizon = min(self._config.prediction_horizon, steps_left)
        occupancy = np.concatenate(
            (self._tracker.occupancy_now()[None], self._tracker.occupancy_ahead(horizon))
        )
        return int(self._plan(occupancy, steps_left, self._robot))

    def last_occupancy_scores(self) -> np.ndarray:
        """Return the current robot-centered 9×9 scores, with NaN off the map."""
        if self._tracker is None or self._robot is None:
            raise RuntimeError("observe a reading before requesting occupancy scores")
        padded = np.pad(self._tracker.occupancy_now(), AUX_SIZE // 2, constant_values=np.nan)
        row, col = self._robot
        return padded[row : row + AUX_SIZE, col : col + AUX_SIZE].copy()

    def _plan(self, occupancy: np.ndarray, steps_left: int, start: Cell) -> Action:
        """Search (cell, step) states and return the root action of the best path."""
        horizon = len(occupancy) - 1
        # Clamp zero risk to zero so the static distance stays admissible.
        risk = -np.log(np.minimum(1.0, 1.0 - occupancy + _RISK_EPSILON)) * self._config.risk_weight
        tie_break = count()
        distance = self._distances[start]
        # Sort missed deadlines after every feasible option, independent of risk weight.
        frontier = [
            (
                distance > steps_left,
                float(distance),
                distance,
                next(tie_break),
                0.0,
                start,
                0,
                Action.WAIT,
            )
        ]
        costs = {(start, 0): 0.0}
        while frontier:
            _, _, distance, _, cost, cell, step, first = heapq.heappop(frontier)
            if cost > costs[cell, step]:
                continue
            if step == horizon or distance == 0:
                return first

            arrival = step + 1
            for action, nxt in self._moves[cell]:
                if step == 0 and occupancy[arrival][nxt] == 1.0:
                    continue
                # Entering a previously occupied cell can cause a swap collision.
                swap_risk = risk[step][nxt] if action != Action.WAIT else 0.0
                new_cost = cost + 1.0 + risk[arrival][nxt] + swap_risk
                state = (nxt, arrival)
                if new_cost >= costs.get(state, float("inf")):
                    continue
                costs[state] = new_cost
                distance = self._distances[nxt]
                heapq.heappush(
                    frontier,
                    (
                        arrival + distance > steps_left,
                        new_cost + distance,
                        distance,
                        next(tie_break),
                        new_cost,
                        nxt,
                        arrival,
                        action if step == 0 else first,
                    ),
                )
        # The robot may have no safe immediate action if all destinations are occupied.
        return Action.WAIT


def _distances_from_goal(grid: GridMap, goal: Cell) -> dict[Cell, int]:
    """Shortest static distance from every reachable cell to the goal."""
    distances = {goal: 0}
    frontier = deque([goal])
    while frontier:
        cell = frontier.popleft()
        for nxt in grid.free_neighbors(cell):
            if nxt not in distances:
                distances[nxt] = distances[cell] + 1
                frontier.append(nxt)
    return distances
