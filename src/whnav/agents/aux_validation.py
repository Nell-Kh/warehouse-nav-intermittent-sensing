"""Score the occupancy head along the policy's validation trajectories."""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np

from whnav.agents.aux_target import aux_target
from whnav.agents.checkpoints import load_controller
from whnav.agents.policy_controller import PolicyController
from whnav.env.scenario import Scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo
from whnav.eval.prediction import auroc
from whnav.eval.results import EpisodeResult
from whnav.eval.runner import run_episode


class _RecordingPolicy:
    """Retain one logit map per action without running a second forward pass."""

    name = "rppo_aux"
    privileged = False

    def __init__(self, policy: PolicyController) -> None:
        self.policy = policy
        self.logits: list[np.ndarray] = []

    def reset(self, static: StaticInfo) -> None:
        self.logits.clear()
        self.policy.reset(static)

    def act(self, obs: dict[str, np.ndarray], info: dict | None = None) -> int:
        action = self.policy.act(obs)
        self.logits.append(self.policy.last_occupancy_logits())
        return action


def _evaluate_chunk(
    scenarios: Sequence[Scenario], *, checkpoint: Path, seed: int, threads: int
) -> tuple[list[EpisodeResult], np.ndarray, np.ndarray]:
    policy = _RecordingPolicy(load_controller(checkpoint, threads=threads))
    episodes, labels, logits = [], [], []
    with closing(WarehouseEnv(scenarios)) as env:
        for scenario in scenarios:
            result, trace = run_episode(
                env, policy, scenario, method=policy.name, train_seed=seed,
                checkpoint=checkpoint.name, record=True,
            )
            episodes.append(result)
            for step, output in zip(trace.steps, policy.logits, strict=True):
                label, mask = aux_target(
                    scenario.grid, step.robot, step.worker_positions, step.outage,
                )
                labels.append(label[mask].astype(bool))
                logits.append(output[mask])
    return episodes, np.concatenate(logits), np.concatenate(labels)


def masked_metrics(
    logits: np.ndarray, labels: np.ndarray, pos_weight: float
) -> tuple[float | None, float | None]:
    """Pool masked cells, reporting undefined quantities as missing values."""
    if not logits.size:
        return None, None
    if not np.isfinite(logits).all():
        raise ValueError("validation occupancy logits must be finite")
    values = logits.astype(np.float64)
    per_cell_loss = np.logaddexp(0.0, np.where(labels, -values, values))
    loss = float((per_cell_loss * np.where(labels, pos_weight, 1.0)).mean())
    auc = auroc(values, labels) if labels.any() and not labels.all() else None
    return auc, loss


def evaluate_auxiliary(
    checkpoint: Path,
    scenarios: Sequence[Scenario],
    *,
    seed: int,
    threads: int,
    n_jobs: int,
    pos_weight: float,
) -> tuple[list[EpisodeResult], float | None, float | None]:
    """Return navigation results and cell-pooled auxiliary metrics in one pass."""
    run = partial(_evaluate_chunk, checkpoint=checkpoint, seed=seed, threads=threads)
    if n_jobs == 1:
        chunks = [run(scenarios)]
    else:
        size = ceil(len(scenarios) / n_jobs)
        batches = [scenarios[i : i + size] for i in range(0, len(scenarios), size)]
        with ProcessPoolExecutor(max_workers=len(batches)) as pool:
            chunks = list(pool.map(run, batches))
    episodes = [episode for results, _, _ in chunks for episode in results]
    auc, loss = masked_metrics(
        np.concatenate([logits for _, logits, _ in chunks]),
        np.concatenate([labels for _, _, labels in chunks]),
        pos_weight,
    )
    return episodes, auc, loss
