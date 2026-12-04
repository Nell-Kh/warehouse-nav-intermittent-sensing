"""Reference controllers (SPEC §3): last-seen A*, privileged A* and the freeze heuristic.

All three replan every step and ignore time: they never predict where workers
will be. That is what makes them references rather than methods.
"""

from typing import Any

import numpy as np

from whnav.env.grid import Action, Cell
from whnav.env.observation import Channel, Scalar
from whnav.eval.controller import StaticInfo
from whnav.planners.astar import next_action


def robot_cell(obs: dict[str, np.ndarray]) -> Cell:
    """The robot's cell, read from the observation (it is known even during an outage)."""
    r, c = np.argwhere(obs["grid"][Channel.ROBOT] > 0.5)[0]
    return int(r), int(c)


def is_valid(obs: dict[str, np.ndarray]) -> bool:
    return bool(obs["scalars"][Scalar.VALID] > 0.5)


class LastSeenAStar:
    """Assume every worker stays where it was last seen; replan every step.

    Memory is one boolean per cell. A valid reading overwrites every cell in the
    window (seen worker -> True, seen empty -> False); cells outside the window,
    and every cell during an outage, keep their value.
    """

    name = "lastseen"
    privileged = False

    def __init__(self) -> None:
        self._static: StaticInfo | None = None
        self._last_seen: np.ndarray | None = None

    def reset(self, static: StaticInfo) -> None:
        self._static = static
        self._last_seen = np.zeros((static.grid.height, static.grid.width), dtype=bool)

    @property
    def last_seen(self) -> np.ndarray:
        """A copy of the memory: True where a worker was last seen."""
        if self._last_seen is None:
            raise RuntimeError("call reset() before using the controller")
        return self._last_seen.copy()

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        if self._last_seen is None:
            raise RuntimeError("call reset() before using the controller")
        if not is_valid(obs):
            return
        self._last_seen[obs["grid"][Channel.SEEN_WORKER] > 0.5] = True
        self._last_seen[obs["grid"][Channel.SEEN_EMPTY] > 0.5] = False

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        self.observe(obs)
        assert self._static is not None and self._last_seen is not None
        avoid = {(int(r), int(c)) for r, c in np.argwhere(self._last_seen)}
        return int(next_action(self._static.grid, robot_cell(obs), self._static.goal, avoid))


class PrivilegedAStar:
    """Avoid the true current worker positions; replan every step.

    A privileged-information reference, not an upper bound: workers move at the
    same time as the robot, so it can still collide.
    """

    name = "privileged"
    privileged = True

    def __init__(self) -> None:
        self._static: StaticInfo | None = None

    def reset(self, static: StaticInfo) -> None:
        self._static = static

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        if self._static is None:
            raise RuntimeError("call reset() before using the controller")
        if info is None:
            raise ValueError("privileged A* needs the simulator info")
        avoid = {tuple(cell) for cell in info["worker_positions"]}
        return int(next_action(self._static.grid, robot_cell(obs), self._static.goal, avoid))


class FreezeHeuristic:
    """Wait during an outage; otherwise act like last-seen A*.

    Waiting in place can still end in a collision when a worker walks in. That is
    expected: the heuristic gets no evasive moves (SPEC §9).
    """

    name = "freeze"
    privileged = False

    def __init__(self) -> None:
        self._inner = LastSeenAStar()

    def reset(self, static: StaticInfo) -> None:
        self._inner.reset(static)

    @property
    def last_seen(self) -> np.ndarray:
        return self._inner.last_seen

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any] | None = None) -> int:
        self._inner.observe(obs)  # raises before reset(); changes nothing during an outage
        if not is_valid(obs):
            return int(Action.WAIT)
        return self._inner.act(obs)
