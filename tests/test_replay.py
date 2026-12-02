"""Replay and determinism tests on real development scenarios (ENV-4, SPEC §2.8).

A scenario must replay identically from its seed, and every controller must face
the same workers and the same outages. The scenarios are generated here from
``configs/scenarios.json``, so the tests never read ``scenarios/*.jsonl``
(those files are not committed and do not exist in CI).
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from whnav.env.grid import Action
from whnav.env.observation import Channel, Scalar
from whnav.env.scenario import Scenario
from whnav.env.scenarios import (
    ScenarioConfig,
    load_scenarios,
    make_base,
    make_scenario_from_base,
    write_jsonl,
)
from whnav.env.warehouse_env import WarehouseEnv
from whnav.env.workers import step_workers

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")
N_SCENARIOS = 20


def dev_scenarios() -> list[Scenario]:
    """20 development scenarios: 20 different bases, every condition and every p."""
    conditions = CONFIG.conditions()
    scenarios = []
    for base_id in range(N_SCENARIOS):
        base = make_base(CONFIG, "dev", base_id)
        pattern, d = conditions[base_id % len(conditions)]
        p = CONFIG.p_grid[base_id % len(CONFIG.p_grid)]
        scenarios.append(make_scenario_from_base(CONFIG, base, p, pattern, d))
    return scenarios


DEV = dev_scenarios()


def always_wait(scenario: Scenario) -> list[int]:
    return [int(Action.WAIT)] * scenario.horizon


def seeded_random(scenario: Scenario, seed: int = 0) -> list[int]:
    rng = np.random.default_rng([seed, scenario.base_id])
    return [int(a) for a in rng.integers(len(Action), size=scenario.horizon)]


def run(env, scenario, actions):
    """Run actions until the episode ends; return (observations, rewards, terminated, infos)."""
    obs, info = env.reset(options={"scenario": scenario})
    observations, rewards, terminated, infos = [obs], [], [], [info]
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        assert trunc is False
        observations.append(obs)
        rewards.append(r)
        terminated.append(term)
        infos.append(info)
        if term:
            break
    return observations, rewards, terminated, infos


def reference_workers(scenario: Scenario) -> list[list[tuple[int, int]]]:
    """Worker positions at t = 0..T, computed from the scenario alone, without the env."""
    rng = np.random.default_rng(scenario.worker_seed)
    workers = list(scenario.workers)
    positions = [[w.pos for w in workers]]
    for _ in range(scenario.horizon):
        workers = step_workers(scenario.grid, workers, scenario.p, rng)
        positions.append([w.pos for w in workers])
    return positions


def assert_same_run(a, b):
    obs_a, rew_a, term_a, info_a = a
    obs_b, rew_b, term_b, info_b = b
    assert len(obs_a) == len(obs_b)
    for x, y in zip(obs_a, obs_b, strict=True):
        assert np.array_equal(x["grid"], y["grid"])
        assert np.array_equal(x["scalars"], y["scalars"])
    assert rew_a == rew_b
    assert term_a == term_b
    assert info_a == info_b


def test_the_dev_sample_covers_every_condition_and_p():
    assert len({sc.base_id for sc in DEV}) == N_SCENARIOS
    assert {(sc.pattern, sc.d) for sc in DEV} == set(CONFIG.conditions())
    assert {sc.p for sc in DEV} == set(CONFIG.p_grid)


# --- the controller never changes the workers ---


@pytest.mark.parametrize("scenario", DEV, ids=lambda sc: sc.scenario_id)
def test_two_controllers_see_the_same_workers(scenario):
    env = WarehouseEnv([scenario])
    reference = reference_workers(scenario)
    for actions in (always_wait(scenario), seeded_random(scenario)):
        *_, infos = run(env, scenario, actions)
        seen = [info["worker_positions"] for info in infos]
        assert len(seen) >= 2
        assert seen == reference[: len(seen)]


def test_the_outage_condition_does_not_change_the_workers():
    """Within one base and p, every column of the heatmap has the same worker trajectories."""
    base = make_base(CONFIG, "dev", 0)
    env = WarehouseEnv(DEV)
    runs = []
    for pattern, d in CONFIG.conditions():
        sc = make_scenario_from_base(CONFIG, base, 0.7, pattern, d)
        *_, infos = run(env, sc, always_wait(sc))
        runs.append([info["worker_positions"] for info in infos])
    assert all(r == runs[0] for r in runs)


# --- the same controller twice gives the same episode ---


@pytest.mark.parametrize("scenario", DEV, ids=lambda sc: sc.scenario_id)
def test_same_controller_twice_is_identical(scenario):
    actions = seeded_random(scenario, seed=1)
    first = run(WarehouseEnv([scenario]), scenario, actions)
    env = WarehouseEnv(DEV)
    for other in DEV[:3]:  # earlier episodes must not leak into this one
        run(env, other, seeded_random(other, seed=2))
    assert_same_run(first, run(env, scenario, actions))


def test_scalars_follow_the_schedule_on_every_dev_scenario():
    env = WarehouseEnv(DEV)
    for sc in DEV:
        observations, *_ = run(env, sc, always_wait(sc))
        since = 0  # no valid reading yet: the count runs from the episode start
        for t, obs in enumerate(observations):
            i = min(t, sc.horizon - 1)
            missing = sc.schedule[i]
            assert obs["scalars"][Scalar.VALID] == (0.0 if missing else 1.0)
            if t == i:  # the terminal observation reuses entry T - 1
                since = since + 1 if missing else 0
            assert obs["scalars"][Scalar.SINCE_VALID] == np.float32(since / sc.horizon)


# --- serialize, deserialize, rerun ---


def test_json_round_trip_replays_identically(tmp_path):
    write_jsonl(DEV, tmp_path / "dev.jsonl")
    loaded = load_scenarios("dev", directory=tmp_path)
    assert loaded == DEV
    env = WarehouseEnv(DEV)
    for original, copy in zip(DEV, loaded, strict=True):
        actions = seeded_random(original, seed=3)
        assert_same_run(run(env, original, actions), run(env, copy, actions))


def test_regenerating_a_scenario_gives_the_same_scenario():
    again = dev_scenarios()
    assert [sc.to_json() for sc in again] == [sc.to_json() for sc in DEV]


# --- a long outage, step by step (SPEC §2.6) ---


def test_long_outage_valid_flag_and_steps_since_valid():
    # The first dev base where always waiting is never hit, so every step is observed.
    for base_id in range(CONFIG.splits["dev"].n_bases):
        base = make_scenario_from_base(
            CONFIG, make_base(CONFIG, "dev", base_id), 0.7, "consecutive", 8
        )
        *_, infos = run(WarehouseEnv([base]), base, always_wait(base))
        if infos[-1]["outcome"] == "deadline":
            break
    else:
        pytest.fail("no dev base survives always waiting")
    T = base.horizon
    # An outage of 8 at the start (no valid reading yet), one valid reading, another outage of 8.
    schedule = [True] * 8 + [False] + [True] * 8 + [False] * (T - 17)
    sc = dataclasses.replace(base, scenario_id="dev-long-outage", schedule=tuple(schedule))
    expected_since = list(range(1, 9)) + [0] + list(range(1, 9)) + [0] * (T - 17)

    observations, *_ = run(WarehouseEnv([sc]), sc, always_wait(sc))
    assert len(observations) == T + 1  # the whole episode, both outages included
    free = ~sc.grid.blocked
    for t, obs in enumerate(observations):
        i = min(t, T - 1)
        scalars, grid = obs["scalars"], obs["grid"]
        assert scalars[Scalar.VALID] == (0.0 if schedule[i] else 1.0)
        assert scalars[Scalar.SINCE_VALID] == np.float32(expected_since[i] / T)
        assert scalars[Scalar.TIME_LEFT] == np.float32((T - i) / T)
        if schedule[i]:
            # The whole window is "not observed", never "seen empty".
            assert not grid[Channel.SEEN_EMPTY].any()
            assert not grid[Channel.SEEN_WORKER].any()
            assert np.array_equal(grid[Channel.NOT_OBSERVED] == 1.0, free)
        else:
            assert grid[Channel.SEEN_EMPTY].any()
