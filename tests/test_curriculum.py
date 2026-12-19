"""Exact short-goal geometry, training-only sampling and mastery progression."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from whnav.agents.curriculum import Curriculum, make_stage0_scenario
from whnav.agents.experiments import fit, load_method_config
from whnav.env.grid import shortest_path_length
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.workers import Heading, WorkerState


@pytest.fixture
def source() -> Scenario:
    """A training map with a detour and worker-occupied candidate cells."""
    open_row = "." * 15
    layout = (open_row, "..#............", "..#............", *([open_row] * 12))
    return make_scenario(
        layout,
        (1, 1),
        (13, 13),
        (WorkerState((3, 1), Heading.S), WorkerState((0, 2), Heading.E)),
        p=0.7,
        worker_seed=14,
        scenario_id="curriculum-source",
        split="train",
        layout_id=5,
        base_id=10,
    )


@pytest.mark.parametrize("k", [2, 4, 6, 8, 10, 12])
def test_stage0_goals_have_exact_distance_and_unoccupied_endpoints(
    source: Scenario, k: int
) -> None:
    rng = np.random.default_rng(13)
    for _ in range(20):
        case = make_stage0_scenario(source, k, rng)
        assert shortest_path_length(case.grid, case.start, case.goal) == k
        assert case.horizon == 2 * k
        assert case.grid.is_free(case.start) and case.grid.is_free(case.goal)
        assert {case.start, case.goal}.isdisjoint(worker.pos for worker in case.workers)
        assert (case.layout, case.start, case.workers) == (
            source.layout,
            source.start,
            source.workers,
        )
        assert (case.p, case.worker_seed, case.layout_id) == (source.p, source.worker_seed, 5)
        assert case.split == "train" and case.pattern == "none"


@pytest.mark.parametrize("split", ["dev", "val", "test"])
def test_curriculum_rejects_nontraining_sources(source: Scenario, split: str) -> None:
    external = replace(source, split=split)
    with pytest.raises(ValueError, match="training"):
        Curriculum([source, external], total_steps=20_000)
    with pytest.raises(ValueError, match="training"):
        make_stage0_scenario(external, 2, np.random.default_rng(1))


def test_each_difficulty_uses_a_fresh_200_episode_window(source: Scenario) -> None:
    schedule = Curriculum([source], total_steps=10_000)
    for k in range(2, 14, 2):
        token = schedule.episode_stage
        assert token == ("stage0", k)
        for index in range(200):
            schedule.step(token, "deadline" if index < 80 else "success")
        assert schedule.k == k + 2
        schedule.step(token, "success")
        assert schedule.progress().rolling_episodes == 0
    assert schedule.stage == "ordered"
    rng = np.random.default_rng(1)
    assert schedule.sample(rng) is source
    while schedule.steps < schedule.full_step:
        schedule.step(schedule.episode_stage, None)
    assert schedule.stage == "full"
    assert schedule.steps == 4000


def test_stall_relaxes_threshold_once_and_hard_cutoff_still_applies(source: Scenario) -> None:
    schedule = Curriculum([source], total_steps=1_500_000)
    first = schedule.episode_stage
    for index in range(200):
        schedule.step(first, "success" if index < 80 else "deadline")
    for _ in range(499_800):
        schedule.step(first, None)
    assert schedule.progress().relaxed_at_step == 500_000
    assert schedule.progress().threshold == 0.4
    assert schedule.k == 4
    while schedule.steps < schedule.full_step:
        schedule.step(schedule.episode_stage, None)
    assert schedule.stage == "full"
    assert schedule.progress().relaxed_at_step == 500_000
    assert schedule.sample(np.random.default_rng(1)) is source


@pytest.mark.parametrize("method", ["ppo4", "rppo", "rppo_aux"])
def test_live_trainers_report_curriculum_and_preserve_default_off(
    source: Scenario, method: str
) -> None:
    base = load_method_config(method)
    assert not base.curriculum
    config = replace(
        base,
        curriculum=True,
        total_timesteps=16,
        num_steps=4,
        num_envs=2,
        num_minibatches=2,
        update_epochs=1,
    )
    recorded = []
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = fit(config, [source], on_update=lambda _agent, update: recorded.append(update))
    finally:
        torch.set_num_threads(original_threads)
    assert tuple(recorded) == result.updates
    assert all(update.curriculum is not None for update in recorded)
    assert recorded[-1].curriculum.stage == "full"
