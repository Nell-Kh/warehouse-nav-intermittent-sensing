"""Fitting p_hat for the motion-predicting planner (ENV-9, SPEC §3 method 4)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from whnav.env.layouts import make_layout
from whnav.env.scenarios import ScenarioConfig, free_cells, make_base, make_scenario_from_base
from whnav.env.workers import WorkerState, legal_headings, step_workers
from whnav.planners.fit_p import (
    P_GRID,
    decision_moves,
    estimate_p_hat,
    fit_p_hat,
    log_likelihood,
    scenario_moves,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")


def random_workers(grid, n, rng):
    cells = free_cells(grid)
    picks = rng.choice(len(cells), n, replace=False)
    workers = []
    for i in picks:
        pos = tuple(int(x) for x in cells[i])
        headings = legal_headings(grid, pos)
        workers.append(WorkerState(pos, headings[int(rng.integers(len(headings)))]))
    return workers


def synthetic_moves(p, seed, n_layouts=10, n_workers=6, steps=400):
    """Worker moves with one known p on generated 15x15 layouts."""
    rules, ks = [], []
    for layout_id in range(n_layouts):
        grid = make_layout(layout_id, 15, 15)
        rng = np.random.default_rng([seed, layout_id])
        workers = random_workers(grid, n_workers, rng)
        is_rule, k = decision_moves(grid, workers, p, rng, steps)
        rules.append(is_rule)
        ks.append(k)
    return np.concatenate(rules), np.concatenate(ks)


@pytest.mark.parametrize("p", [0.3, 0.7, 0.95])
def test_recovers_a_known_p(p):
    is_rule, k = synthetic_moves(p, seed=1)
    assert len(k) > 5000
    assert abs(fit_p_hat(is_rule, k) - p) <= 0.02


def test_matches_the_closed_form():
    # With k = 2 everywhere, P(rule move) = p + (1 - p) / 2, so p = 2 * share - 1.
    is_rule = np.array([True] * 85 + [False] * 15)
    assert fit_p_hat(is_rule, np.full(100, 2)) == pytest.approx(0.7)
    # With k = 3: P(rule move) = p + (1 - p) / 3, so p = (3 * share - 1) / 2.
    is_rule = np.array([True] * 80 + [False] * 20)
    assert fit_p_hat(is_rule, np.full(100, 3)) == pytest.approx(0.7)


def test_counting_gives_the_per_move_likelihood():
    """The count-based log-likelihood equals the sum over moves, written out directly."""
    is_rule, k = synthetic_moves(0.7, seed=3, n_layouts=1, steps=60)
    ps = P_GRID[:-1]  # leave out p = 1, where a non-rule move has probability 0
    direct = np.log(ps[:, None] * is_rule[None, :] + (1 - ps[:, None]) / k[None, :]).sum(axis=1)
    assert np.allclose(log_likelihood(is_rule, k, ps), direct)


def test_clips_at_the_ends_of_the_range():
    assert fit_p_hat(np.ones(50, dtype=bool), np.full(50, 2)) == 1.0
    # Fewer rule moves than chance alone would give: the estimate stops at 0.
    is_rule = np.array([True] * 30 + [False] * 70)
    assert fit_p_hat(is_rule, np.full(100, 2)) == 0.0


def test_only_informative_moves_are_recorded():
    is_rule, k = synthetic_moves(0.7, seed=2, n_layouts=2, steps=100)
    assert k.min() >= 2 and k.max() <= 3
    is_rule, _ = synthetic_moves(1.0, seed=2, n_layouts=2, steps=100)
    assert is_rule.all()


def test_simulation_uses_the_same_random_draws_as_the_env():
    """Same generator consumption as step_workers, so the trajectories are the scenario's own."""
    grid = make_layout(0, 15, 15)
    workers = random_workers(grid, 6, np.random.default_rng(0))
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    decision_moves(grid, workers, 0.7, a, 50)
    states = workers
    for _ in range(50):
        states = step_workers(grid, states, 0.7, b)
    assert a.bit_generator.state == b.bit_generator.state


def test_training_scenarios_with_one_p():
    scenarios = [
        make_scenario_from_base(CONFIG, make_base(CONFIG, "train", i), 0.7, "none", 0)
        for i in range(300)
    ]
    p_hat, n = estimate_p_hat(scenarios)
    assert n > 3000
    assert abs(p_hat - 0.7) <= 0.03


def test_scenario_moves_are_reproducible():
    sc = make_scenario_from_base(CONFIG, make_base(CONFIG, "train", 0), 0.7, "none", 0)
    first, second = scenario_moves(sc), scenario_moves(sc)
    assert all(np.array_equal(x, y) for x, y in zip(first, second, strict=True))


def test_refuses_anything_but_the_training_split():
    dev = make_scenario_from_base(CONFIG, make_base(CONFIG, "dev", 0), 0.7, "none", 0)
    with pytest.raises(ValueError, match="training split"):
        estimate_p_hat([dev])
    train = make_scenario_from_base(CONFIG, make_base(CONFIG, "train", 0), 0.7, "none", 0)
    with pytest.raises(ValueError, match="training split"):
        estimate_p_hat([train, dataclasses.replace(train, split="test")])


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_p_hat(np.array([], dtype=bool), np.array([], dtype=int))
    with pytest.raises(ValueError):
        fit_p_hat(np.array([True]), np.array([1]))
    with pytest.raises(ValueError):
        fit_p_hat(np.array([True, False]), np.array([2]))
