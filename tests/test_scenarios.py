import dataclasses
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from whnav.env.grid import Action, shortest_path_length
from whnav.env.layouts import layout_problems
from whnav.env.outages import is_feasible, outage_runs
from whnav.env.scenario import Scenario
from whnav.env.scenarios import (
    ScenarioConfig,
    generate_split,
    load_scenarios,
    make_base,
    make_scenario_from_base,
    scenario_id,
    sha256_file,
    summarize,
    train_condition,
    write_jsonl,
)
from whnav.env.warehouse_env import WarehouseEnv
from whnav.env.workers import legal_headings

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")

# The project config with small splits, so the tests stay fast.
SMALL = dataclasses.replace(
    CONFIG,
    splits={
        "train": dataclasses.replace(CONFIG.splits["train"], n_bases=400),
        "dev": dataclasses.replace(CONFIG.splits["dev"], n_bases=3),
        "val": dataclasses.replace(CONFIG.splits["val"], n_bases=3),
        "test": dataclasses.replace(CONFIG.splits["test"], n_bases=5),
    },
)


@pytest.fixture(scope="module")
def splits():
    return {split: generate_split(SMALL, split) for split in ("train", "dev", "val", "test")}


# --- held-out splits ---


def test_splits_use_disjoint_layouts_and_worker_seeds(splits):
    layouts = {s: {sc.layout_id for sc in scs} for s, scs in splits.items()}
    seeds = {s: {sc.worker_seed for sc in scs} for s, scs in splits.items()}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not layouts[a] & layouts[b], (a, b)
            assert not seeds[a] & seeds[b], (a, b)
    for split, scs in splits.items():
        first, last = CONFIG.splits[split].layout_ids
        assert all(first <= sc.layout_id < last for sc in scs)


def test_scenario_ids_are_unique(splits):
    ids = [sc.scenario_id for scs in splits.values() for sc in scs]
    assert len(ids) == len(set(ids))


# --- every scenario is valid ---


def test_every_scenario_is_valid(splits):
    for scs in splits.values():
        for sc in scs:
            grid = sc.grid
            assert layout_problems(grid) == []
            assert grid.blocked.shape == (CONFIG.height, CONFIG.width)
            assert sc.shortest_path >= CONFIG.min_distance
            assert sc.shortest_path == shortest_path_length(grid, sc.start, sc.goal)
            assert sc.horizon == 2 * sc.shortest_path
            assert sc.p in CONFIG.p_grid
            assert len(sc.workers) == CONFIG.n_workers
            positions = [w.pos for w in sc.workers]
            assert len(set(positions)) == len(positions)
            for w in sc.workers:
                assert grid.is_free(w.pos) and w.heading in legal_headings(grid, w.pos)
                distance = abs(w.pos[0] - sc.start[0]) + abs(w.pos[1] - sc.start[1])
                assert distance > CONFIG.worker_exclusion_radius
            if sc.pattern != "none":
                assert sc.f == CONFIG.f and is_feasible(sc.horizon, sc.f, sc.d)
                runs = outage_runs(np.array(sc.schedule))
                assert runs and all(length == sc.d for _, length in runs)


def test_no_worker_can_hit_the_robot_on_the_first_step(splits):
    # exclusion radius 2: after one simultaneous step the distance is still >= 1
    for sc in splits["test"][:24]:
        env = WarehouseEnv([sc])
        for action in Action:
            env.reset(options={"scenario": sc})
            _, _, _, _, info = env.step(action)
            assert info["outcome"] != "collision"


# --- crossed design (dev, val, test) ---


@pytest.mark.parametrize("split", ["dev", "val", "test"])
def test_crossed_design_is_complete(splits, split):
    scs = splits[split]
    conditions = CONFIG.conditions()
    expected = {
        (b, p, pattern, d)
        for b in range(SMALL.splits[split].n_bases)
        for p in CONFIG.p_grid
        for pattern, d in conditions
    }
    got = Counter((sc.base_id, sc.p, sc.pattern, sc.d) for sc in scs)
    assert set(got) == expected and all(n == 1 for n in got.values())


def test_a_base_is_identical_under_every_condition(splits):
    by_base: dict[int, list[Scenario]] = {}
    for sc in splits["test"]:
        by_base.setdefault(sc.base_id, []).append(sc)
    for scs in by_base.values():
        fixed = {(sc.layout, sc.start, sc.goal, sc.workers, sc.worker_seed) for sc in scs}
        assert len(fixed) == 1


def test_outage_schedule_depends_on_pattern_and_d_not_on_p(splits):
    schedules: dict[tuple, set] = {}
    for sc in splits["test"]:
        schedules.setdefault((sc.base_id, sc.pattern, sc.d), set()).add(sc.schedule)
    assert all(len(s) == 1 for s in schedules.values())
    # and different durations of one base give different schedules
    base0 = {k[1:]: next(iter(v)) for k, v in schedules.items() if k[0] == 0}
    outage = [v for k, v in base0.items() if k[0] != "none"]
    assert len(set(outage)) == len(outage)


# --- training mix ---


def test_training_mix():
    n = 4000
    drawn = [train_condition(CONFIG, b) for b in range(n)]
    share_none = sum(pattern == "none" for _, pattern, _ in drawn) / n
    assert share_none == pytest.approx(CONFIG.train_no_outage_share, abs=0.02)
    outage = Counter((pattern, d) for _, pattern, d in drawn if pattern != "none")
    assert set(outage) == set(CONFIG.outage_conditions())
    expected = len(drawn) * (1 - share_none) / len(outage)
    assert all(abs(c - expected) < 0.15 * expected for c in outage.values())
    p_counts = Counter(p for p, _, _ in drawn)
    assert set(p_counts) == set(CONFIG.p_grid)


def test_train_split_has_one_scenario_per_base(splits):
    scs = splits["train"]
    assert [sc.base_id for sc in scs] == list(range(SMALL.splits["train"].n_bases))


# --- determinism ---


def test_generating_twice_gives_the_same_file(tmp_path):
    a = write_jsonl(generate_split(SMALL, "val"), tmp_path / "a.jsonl")
    b = write_jsonl(generate_split(SMALL, "val"), tmp_path / "b.jsonl")
    assert a == b == sha256_file(tmp_path / "a.jsonl")


def test_a_base_does_not_depend_on_other_bases_or_order():
    late = make_base(CONFIG, "test", 7)
    for b in range(7):
        make_base(CONFIG, "test", b)
    assert make_base(CONFIG, "test", 7) == late


def test_changing_the_worker_count_does_not_move_start_goal_or_outages():
    more = dataclasses.replace(CONFIG, n_workers=CONFIG.n_workers + 2)
    a, b = make_base(CONFIG, "dev", 1), make_base(more, "dev", 1)
    assert (a.start, a.goal, a.worker_seed) == (b.start, b.goal, b.worker_seed)
    sa = make_scenario_from_base(CONFIG, a, 0.7, "consecutive", 4)
    sb = make_scenario_from_base(more, b, 0.7, "consecutive", 4)
    assert sa.schedule == sb.schedule


def test_committed_dev_hash_matches(tmp_path):
    # Catches any change to layouts, bases, outages or serialization, and numpy
    # versions whose random streams differ. Bump generator_version and commit new
    # hashes (scripts/generate_scenarios.py --write-hashes) when the change is wanted.
    committed = json.loads((ROOT / "configs" / "scenario_hashes.json").read_text())
    assert committed["generator_version"] == CONFIG.generator_version
    digest = write_jsonl(generate_split(CONFIG, "dev"), tmp_path / "dev.jsonl")
    assert digest == committed["splits"]["dev"]


# --- files ---


def test_json_round_trip_is_lossless(splits, tmp_path):
    scs = splits["test"]
    digest = write_jsonl(scs, tmp_path / "test.jsonl")
    assert load_scenarios("test", tmp_path) == scs
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps({"splits": {"test": digest}}))
    assert load_scenarios("test", tmp_path, hashes=hashes) == scs
    hashes.write_text(json.dumps({"splits": {"test": "0" * 64}}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_scenarios("test", tmp_path, hashes=hashes)


def test_scenarios_run_in_the_environment(splits):
    rng = np.random.default_rng(0)
    scs = splits["train"][:50]
    env = WarehouseEnv(scs)
    outcomes = Counter()
    for sc in scs:
        env.reset(options={"scenario": sc})
        done = False
        while not done:
            _, _, done, _, info = env.step(int(rng.integers(5)))
        outcomes[info["outcome"]] += 1
    assert sum(outcomes.values()) == 50


def test_summary(splits):
    s = summarize(splits["test"])
    assert s["scenarios"] == len(splits["test"])
    assert list(s["realized_f"])[:2] == ["none", "scattered"]
    assert s["realized_f"]["none"]["max"] == 0.0


def test_scenario_id_format():
    assert scenario_id("test", 42, 0.7, "consecutive", 4) == "test-b00042-p0.70-consecutive-d4"
    assert scenario_id("dev", 3, 1.0, "none", 0) == "dev-b00003-p1.00-none"


# --- configuration checks ---


def test_project_config_is_valid():
    assert CONFIG.conditions()[0] == ("none", 0)
    assert len(CONFIG.conditions()) == 2 + len(CONFIG.d_grid)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min_distance": 10}, "infeasible"),  # d = 8 needs f*T >= 8, T = 20 gives 6
        ({"d_grid": (1, 2)}, "d_grid"),
        ({"p_grid": (0.5, 1.2)}, "p_grid"),
        ({"train_no_outage_share": 1.0}, "train_no_outage_share"),
    ],
)
def test_invalid_configs_fail_loudly(changes, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(CONFIG, **changes)


def test_overlapping_layout_ranges_are_rejected():
    splits = dict(CONFIG.splits)
    splits["dev"] = dataclasses.replace(splits["dev"], layout_ids=(250, 330))
    with pytest.raises(ValueError, match="overlap"):
        dataclasses.replace(CONFIG, splits=splits)


def test_base_id_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        make_base(CONFIG, "test", CONFIG.splits["test"].n_bases)
