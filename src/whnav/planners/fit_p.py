"""Fit the rule adherence ``p_hat`` assumed by the motion-predicting planner (SPEC §3, method 4).

The planner knows the form of the worker rule but not the true ``p``. It gets one
number, estimated here by maximum likelihood from the worker moves in the training
split, the same trajectories the learned methods train on. Validation and test
scenarios are never used.

At a decision point with ``k >= 1`` forward options (legal moves except back), a
worker takes the rule heading with probability ``p`` and a uniform forward option
otherwise. The rule heading is always one of the forward options, so

    P(rule move) = p + (1 - p) / k,    P(each other forward option) = (1 - p) / k.

Moves with ``k = 1`` carry no information (both branches give the same move), and
at a dead end (``k = 0``) both branches turn back, so only ``k >= 2`` is recorded.

Usage, after ``python scripts/generate_scenarios.py --check``::

    python -m whnav.planners.fit_p
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence

import numpy as np

from whnav.env.grid import GridMap
from whnav.env.scenario import Scenario
from whnav.env.workers import (
    WorkerState,
    forward_options,
    is_decision_point,
    rule_heading,
    step_worker,
)

P_GRID = np.linspace(0.0, 1.0, 1001)


def decision_moves(
    grid: GridMap,
    workers: Sequence[WorkerState],
    p: float,
    rng: np.random.Generator,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the workers for ``steps`` steps and record their informative moves.

    Workers move in list order and share ``rng``, exactly like ``step_workers``,
    so with a scenario's worker generator this reproduces its trajectories.
    Returns ``(is_rule, k)``: whether each move at a decision point with ``k >= 2``
    forward options followed the rule, and that ``k``.
    """
    is_rule: list[bool] = []
    ks: list[int] = []
    states = list(workers)
    for _ in range(steps):
        moved = []
        for state in states:
            new = step_worker(grid, state, p, rng)
            if is_decision_point(grid, state):
                k = len(forward_options(grid, state))
                if k >= 2:
                    is_rule.append(new.heading == rule_heading(grid, state))
                    ks.append(k)
            moved.append(new)
        states = moved
    return np.array(is_rule, dtype=bool), np.array(ks, dtype=np.int64)


def scenario_moves(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Informative worker moves over the scenario's full horizon ``T``."""
    rng = np.random.default_rng(scenario.worker_seed)
    return decision_moves(scenario.grid, scenario.workers, scenario.p, rng, scenario.horizon)


def log_likelihood(is_rule: np.ndarray, k: np.ndarray, ps: np.ndarray = P_GRID) -> np.ndarray:
    """Log-likelihood of the recorded moves at every candidate ``p`` in ``ps``.

    Depends on the moves only through how many rule and other moves there are for
    each ``k``, so millions of moves cost no more than a handful.
    """
    is_rule = np.asarray(is_rule, dtype=bool)
    k = np.asarray(k)
    if is_rule.shape != k.shape or is_rule.ndim != 1:
        raise ValueError("is_rule and k must be 1-D arrays of the same length")
    if np.any(k < 2):
        raise ValueError("only moves with at least two forward options are informative")
    total = np.zeros_like(ps, dtype=float)
    with np.errstate(divide="ignore"):  # p = 1 and a non-rule move: log(0) = -inf
        for kk in np.unique(k):
            rule = int(np.count_nonzero(is_rule & (k == kk)))
            other = int(np.count_nonzero(~is_rule & (k == kk)))
            other_prob = (1.0 - ps) / kk
            total += rule * np.log(ps + other_prob)
            if other:
                total += other * np.log(other_prob)
    return total


def fit_p_hat(is_rule: np.ndarray, k: np.ndarray, ps: np.ndarray = P_GRID) -> float:
    """Maximum-likelihood ``p`` on the grid ``ps`` (step 0.001 by default)."""
    if len(is_rule) == 0:
        raise ValueError("no informative moves to fit p_hat on")
    return float(ps[np.argmax(log_likelihood(is_rule, k, ps))])


def estimate_p_hat(scenarios: Iterable[Scenario]) -> tuple[float, int]:
    """``p_hat`` and the number of moves it rests on, from training scenarios only."""
    rules, ks = [], []
    for sc in scenarios:
        if sc.split != "train":
            raise ValueError(f"p_hat is fitted on the training split only, got {sc.scenario_id}")
        is_rule, k = scenario_moves(sc)
        rules.append(is_rule)
        ks.append(k)
    is_rule = np.concatenate(rules) if rules else np.array([], dtype=bool)
    k = np.concatenate(ks) if ks else np.array([], dtype=np.int64)
    return fit_p_hat(is_rule, k), len(k)


def main() -> None:
    from whnav.env.scenarios import load_scenarios

    parser = argparse.ArgumentParser(description="Fit p_hat on the training split.")
    parser.add_argument("--directory", default="scenarios")
    parser.add_argument("--hashes", default="configs/scenario_hashes.json")
    args = parser.parse_args()
    scenarios = load_scenarios("train", directory=args.directory, hashes=args.hashes)
    p_hat, n = estimate_p_hat(scenarios)
    print(f"p_hat = {p_hat:.3f} from {n} decision-point moves in {len(scenarios)} scenarios")


if __name__ == "__main__":
    main()
