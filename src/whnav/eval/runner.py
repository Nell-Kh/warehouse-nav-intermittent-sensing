"""Run controllers on fixed scenarios and optionally record observation replays."""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal, overload

import gymnasium as gym
import numpy as np

from whnav.env.grid import Cell
from whnav.env.rules import Outcome
from whnav.env.scenario import Scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import Controller, StaticInfo
from whnav.eval.results import EpisodeResult


@dataclass(frozen=True)
class TraceStep:
    """One action's input observation, simulator state and resulting reward."""

    observation: dict[str, np.ndarray]
    action: int
    reward: float
    robot: Cell
    worker_positions: tuple[Cell, ...]
    outage: bool


@dataclass(frozen=True)
class EpisodeTrace:
    """The chronological action-selection steps of an evaluation episode."""

    scenario_id: str
    steps: tuple[TraceStep, ...]

    def save(self, path: str | Path) -> None:
        """Save compressed arrays readable without pickle, typically under ``replays/``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        workers = np.asarray([step.worker_positions for step in self.steps], dtype=int)
        np.savez_compressed(
            path,
            scenario_id=self.scenario_id,
            grid=np.stack([step.observation["grid"] for step in self.steps]),
            scalars=np.stack([step.observation["scalars"] for step in self.steps]),
            actions=[step.action for step in self.steps],
            rewards=[step.reward for step in self.steps],
            robot=[step.robot for step in self.steps],
            worker_positions=workers.reshape(len(self.steps), -1, 2),
            outage=[step.outage for step in self.steps],
        )


@overload
def run_episode(
    env: gym.Env,
    controller: Controller,
    scenario: Scenario,
    *,
    method: str,
    train_seed: int = -1,
    checkpoint: str | None = None,
    record: Literal[False] = False,
) -> EpisodeResult: ...


@overload
def run_episode(
    env: gym.Env,
    controller: Controller,
    scenario: Scenario,
    *,
    method: str,
    train_seed: int = -1,
    checkpoint: str | None = None,
    record: Literal[True],
) -> tuple[EpisodeResult, EpisodeTrace]: ...


def run_episode(
    env: gym.Env,
    controller: Controller,
    scenario: Scenario,
    *,
    method: str,
    train_seed: int = -1,
    checkpoint: str | None = None,
    record: bool = False,
) -> EpisodeResult | tuple[EpisodeResult, EpisodeTrace]:
    """Play a scenario from reset to completion using the given controller."""
    if controller.privileged and (controller.name != "privileged" or method != "privileged"):
        raise ValueError("only the privileged A* reference may receive simulator info")
    obs, info = env.reset(options={"scenario": scenario})
    seed_bytes = sha256(f"{train_seed}:{scenario.scenario_id}".encode()).digest()[:8]
    static = StaticInfo(
        scenario.grid,
        scenario.start,
        scenario.goal,
        scenario.horizon,
        episode_seed=int.from_bytes(seed_bytes, "big"),
    )
    controller.reset(static)
    trace: list[TraceStep] = []
    total_reward = 0.0
    start = perf_counter()
    while True:
        # The ground truth belongs to the observation used for this action.
        if record:
            observed = {key: array.copy() for key, array in obs.items()}
            robot = info["robot"]
            workers = tuple(info["worker_positions"])
            outage = info["outage"]
        action = controller.act(obs, info) if controller.privileged else controller.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if record:
            trace.append(TraceStep(observed, action, float(reward), robot, workers, outage))
        if terminated or truncated:
            break

    outcome = Outcome(info["outcome"])
    if not outcome.is_terminal:
        raise ValueError(f"{scenario.scenario_id}: evaluation stopped without a terminal outcome")
    result = EpisodeResult(
        method=method,
        train_seed=train_seed,
        checkpoint=checkpoint,
        scenario_id=scenario.scenario_id,
        split=scenario.split,
        base_id=scenario.base_id,
        layout_id=scenario.layout_id,
        pattern=scenario.pattern,
        d=scenario.d,
        p=scenario.p,
        f=scenario.f,
        f_realized=scenario.f_realized,
        outcome=outcome.value,
        steps=info["t"],
        episode_return=total_reward,
        horizon=scenario.horizon,
        shortest_path=scenario.shortest_path,
        wall_clock_s=perf_counter() - start,
    )
    return (result, EpisodeTrace(scenario.scenario_id, tuple(trace))) if record else result


# Each process constructs and reuses its own controller.
_worker_controller: Controller | None = None


def _init_worker(make_controller: Callable[[], Controller]) -> None:
    """Initialize evaluation state inside one process."""
    global _worker_controller
    _worker_controller = make_controller()


def _evaluate_scenario(
    scenario: Scenario,
    *,
    method: str,
    train_seed: int,
    checkpoint: str | None,
    controller: Controller | None = None,
) -> EpisodeResult:
    """Build an environment of the correct shape and play one episode."""
    if controller is None:
        controller = _worker_controller
    if controller is None:
        raise RuntimeError("evaluation worker has no controller")
    with closing(WarehouseEnv([scenario])) as env:
        return run_episode(
            env, controller, scenario, method=method, train_seed=train_seed, checkpoint=checkpoint
        )


def evaluate(
    make_controller: Callable[[], Controller],
    scenarios: Sequence[Scenario],
    *,
    method: str,
    train_seed: int = -1,
    n_jobs: int = 1,
    checkpoint: str | None = None,
) -> list[EpisodeResult]:
    """Evaluate scenarios in input order with a picklable factory for parallel runs.

    Changing ``n_jobs`` preserves episode results except for the measured wall time.
    """
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    if not scenarios:
        return []
    run = partial(_evaluate_scenario, method=method, train_seed=train_seed, checkpoint=checkpoint)
    if n_jobs == 1:
        controller = make_controller()
        return [run(scenario, controller=controller) for scenario in scenarios]
    jobs = min(n_jobs, len(scenarios))
    chunk_size = (len(scenarios) + jobs - 1) // jobs
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=_init_worker, initargs=(make_controller,)
    ) as pool:
        return list(pool.map(run, scenarios, chunksize=chunk_size))
