"""Training-only scenario sampling for short-goal and ordered-length curricula."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from whnav.env.grid import Cell
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.scenarios import bfs_distances

Stage = Literal["stage0", "ordered", "full"]
EpisodeStage = tuple[Stage, int]
WINDOW = 200
FIRST_DISTANCE = 2
REAL_DISTANCE = 14
STALL_STEPS = 500_000
INITIAL_THRESHOLD = 0.60
RELAXED_THRESHOLD = 0.40


@lru_cache(maxsize=4096)
def _goal_layers(source: Scenario) -> dict[int, tuple[Cell, ...]]:
    """Index free goals by BFS distance while excluding workers' starts."""
    occupied = {worker.pos for worker in source.workers}
    if source.split != "train" or source.pattern != "none" or source.start in occupied:
        raise ValueError("stage 0 requires an unoccupied start in a no-outage training case")
    layers: dict[int, list[Cell]] = {}
    for goal, distance in bfs_distances(source.grid, source.start).items():
        if FIRST_DISTANCE <= distance < REAL_DISTANCE and goal not in occupied:
            layers.setdefault(distance, []).append(goal)
    return {distance: tuple(goals) for distance, goals in layers.items()}


def make_stage0_scenario(source: Scenario, k: int, rng: np.random.Generator) -> Scenario:
    """Sample a training-only goal exactly k moves from the original start."""
    goals = _goal_layers(source).get(k, ())
    if not goals:
        raise ValueError(f"{source.scenario_id} has no eligible goal at distance {k}")
    goal = goals[int(rng.integers(len(goals)))]
    row, col = goal
    return make_scenario(
        source.layout,
        source.start,
        goal,
        source.workers,
        p=source.p,
        worker_seed=source.worker_seed,
        scenario_id=f"{source.scenario_id}-stage0-{k}-{row}-{col}",
        split="train",
        layout_id=source.layout_id,
        base_id=source.base_id,
    )


@dataclass(frozen=True)
class CurriculumProgress:
    """The current sampling stage and its most recent completed episodes."""

    k: int
    stage: Stage
    rolling_success_rate: float | None
    rolling_episodes: int
    threshold: float
    relaxed_at_step: int | None


class Curriculum:
    """Share one progress clock and mastery window across the vector environments."""

    def __init__(self, scenarios: Sequence[Scenario], total_steps: int) -> None:
        if not scenarios or any(scenario.split != "train" for scenario in scenarios):
            raise ValueError("the curriculum accepts only training scenarios")
        self._scenarios = tuple(scenarios)
        self._no_outage = tuple(case for case in scenarios if case.pattern == "none")
        if not self._no_outage:
            raise ValueError("the curriculum requires no-outage training scenarios")
        self._ordered = sorted(scenarios, key=lambda case: case.shortest_path)
        self._lengths = [case.shortest_path for case in self._ordered]
        self.full_step = total_steps * 2 // 5
        self.steps = 0
        self.k = FIRST_DISTANCE
        self.stage: Stage = "stage0" if self.full_step else "full"
        self._recent: deque[bool] = deque(maxlen=WINDOW)
        self._eligible: dict[int, tuple[Scenario, ...]] = {}
        self._last_advance = 0
        self._ordered_start = 0
        self._threshold = INITIAL_THRESHOLD
        self._relaxed_at: int | None = None

    @property
    def episode_stage(self) -> EpisodeStage:
        """Identify the stage and difficulty at the start of an episode."""
        return self.stage, self.k

    def progress(self) -> CurriculumProgress:
        """Return metrics for the stage that will supply the next episode."""
        n = len(self._recent)
        return CurriculumProgress(
            self.k,
            self.stage,
            sum(self._recent) / n if n else None,
            n,
            self._threshold,
            self._relaxed_at,
        )

    def sample(self, rng: np.random.Generator) -> Scenario:
        """Sample uniformly from the scenarios eligible at this point in training."""
        if self.stage == "stage0":
            if self.k not in self._eligible:
                self._eligible[self.k] = tuple(
                    case for case in self._no_outage if self.k in _goal_layers(case)
                )
            candidates = self._eligible[self.k]
            if not candidates:
                raise ValueError(f"no training scenario supports a goal at distance {self.k}")
            source = candidates[int(rng.integers(len(candidates)))]
            return make_stage0_scenario(source, self.k, rng)
        if self.stage == "ordered":
            fraction = (self.steps - self._ordered_start) / (self.full_step - self._ordered_start)
            cutoff = self._lengths[int(fraction * (len(self._lengths) - 1))]
            # Include every scenario tied at the cutoff.
            return self._ordered[int(rng.integers(bisect_right(self._lengths, cutoff)))]
        return self._scenarios[int(rng.integers(len(self._scenarios)))]

    def step(self, episode_stage: EpisodeStage, outcome: str | None) -> None:
        """Advance one transition and observe a completed episode from the current stage."""
        self.steps += 1
        finished_current = outcome is not None and episode_stage == self.episode_stage
        if finished_current:
            self._recent.append(outcome == "success")
        if self.stage != "full" and self.steps >= self.full_step:
            self.stage = "full"
            self._recent.clear()
            return
        if self.stage != "stage0":
            return

        stalled = self._relaxed_at is None and self.steps - self._last_advance >= STALL_STEPS
        if stalled:
            self._threshold = RELAXED_THRESHOLD
            self._relaxed_at = self.steps
        if (finished_current or stalled) and len(self._recent) == WINDOW:
            if sum(self._recent) / WINDOW >= self._threshold:
                self.k += 2
                self._last_advance = self.steps
                self._recent.clear()
                if self.k == REAL_DISTANCE:
                    self.stage = "ordered"
                    self._ordered_start = self.steps


class CurriculumEnv(gym.Wrapper):
    """Select each training scenario while passing simulator transitions through unchanged."""

    def __init__(self, env: gym.Env, curriculum: Curriculum) -> None:
        super().__init__(env)
        self._curriculum = curriculum
        self._rng: np.random.Generator | None = None
        self._episode_stage = curriculum.episode_stage

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Pick the next training scenario using the environment's private seeded RNG."""
        if seed is not None or self._rng is None:
            self._rng = np.random.default_rng(seed)
        self._episode_stage = self._curriculum.episode_stage
        scenario = self._curriculum.sample(self._rng)
        return self.env.reset(seed=seed, options={**(options or {}), "scenario": scenario})

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Record terminal success independently of the observation and reward."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._curriculum.step(self._episode_stage, info["outcome"] if terminated else None)
        return observation, reward, terminated, truncated, info
