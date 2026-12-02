"""Small environment for testing the runner without simulator dynamics."""

from typing import Any

import gymnasium as gym
import numpy as np


class FakeEnv(gym.Env):
    """Return one observation and a one-step success."""

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start the fake episode with ground-truth info kept separate."""
        assert options is not None
        scenario = options["scenario"]
        self.observation = {
            "grid": np.zeros((6, scenario.grid.height, scenario.grid.width), dtype=np.float32),
            "scalars": np.ones(3, dtype=np.float32),
        }
        self.info = {
            "scenario_id": scenario.scenario_id,
            "t": 0,
            "outcome": "running",
            "robot": scenario.start,
            "worker_positions": [(1, 2)],
            "outage": False,
        }
        self.reward = 1.0 - 0.5 / scenario.horizon
        return self.observation, self.info

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Return the fake terminal transition."""
        return (
            self.observation,
            self.reward,
            True,
            False,
            {**self.info, "outcome": "success", "t": 1},
        )


class CutoffEnv(FakeEnv):
    """Simulate an artificial cutoff before an episode reaches its outcome."""

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Return a truncated transition with the scenario still running."""
        return self.observation, 0.0, False, True, {**self.info, "t": 1}
