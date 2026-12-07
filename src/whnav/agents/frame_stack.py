"""Fixed observation history shared by training and evaluation."""

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

Observation = dict[str, NDArray[np.float32]]
_OBSERVATION_KEYS = ("grid", "scalars")


class FrameBuffer:
    """Build a channel-wise stack of the latest k observations, oldest first."""

    def __init__(self, k: int = 4) -> None:
        if k < 1:
            raise ValueError("frame stack size must be positive")
        self._frames: deque[Observation] = deque(maxlen=k)
        self._k = k

    def clear(self) -> None:
        """Forget all observations from the previous episode."""
        self._frames.clear()

    def reset(self, obs: Observation) -> Observation:
        """Start an episode with k copies of its first observation."""
        self.clear()
        return self.push(obs)

    def push(self, obs: Observation) -> Observation:
        """Snapshot the latest frame and pad the history if it is empty."""
        frame = {key: np.array(obs[key], dtype=np.float32, copy=True) for key in _OBSERVATION_KEYS}
        if self._frames:
            self._frames.append(frame)
        else:
            self._frames.extend([frame] * self._k)
        return {
            key: np.concatenate([past[key] for past in self._frames], axis=0)
            for key in _OBSERVATION_KEYS
        }


class FrameStack(gym.Wrapper):
    """Stack grid channels and scalars separately around a WarehouseEnv."""

    def __init__(self, env: gym.Env, k: int = 4) -> None:
        super().__init__(env)
        self._buffer = FrameBuffer(k)
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("FrameStack requires a Dict observation space")
        stacked_spaces = {}
        for key in _OBSERVATION_KEYS:
            base = env.observation_space[key]
            if not isinstance(base, spaces.Box):
                raise TypeError(f"FrameStack requires a Box observation space for {key}")
            stacked_spaces[key] = spaces.Box(
                low=np.concatenate([base.low] * k, axis=0),
                high=np.concatenate([base.high] * k, axis=0),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(stacked_spaces)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Reset the environment and pad a fresh stack from the reset frame."""
        obs, info = super().reset(seed=seed, options=options)
        return self._buffer.reset(obs), info

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Step the environment and append its returned observation."""
        obs, reward, terminated, truncated, info = super().step(action)
        return self._buffer.push(obs), reward, terminated, truncated, info
