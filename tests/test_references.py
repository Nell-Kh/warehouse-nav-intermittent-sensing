"""Reference controllers: last-seen A*, privileged A*, freeze heuristic (ENV-5, ENV-6, SPEC §3)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from whnav.env.grid import Action, GridMap, shortest_path_length
from whnav.env.observation import encode_observation
from whnav.env.scenario import make_scenario
from whnav.env.scenarios import ScenarioConfig, free_cells, make_base, make_scenario_from_base
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo
from whnav.eval.runner import evaluate, run_episode
from whnav.planners.astar import astar, first_action, next_action
from whnav.planners.references import FreezeHeuristic, LastSeenAStar, PrivilegedAStar

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ScenarioConfig.load(ROOT / "configs" / "scenarios.json")

# The direct way east along row 1 is 4 steps; around the shelf it is 8.
LOOP = GridMap.from_strings(
    [
        "#######",
        "#.....#",
        "#.###.#",
        "#.....#",
        "#######",
    ]
)
# A long loop: from (1, 1) the window reaches column 4, from (1, 8) only columns 5 to 11.
LONG = GridMap.from_strings(
    [
        "############",
        "#..........#",
        "#.########.#",
        "#..........#",
        "############",
    ]
)


def observe(grid, robot, goal, workers=(), outage=False):
    """The observation a controller gets at ``robot`` with these workers around."""
    return encode_observation(grid, robot, goal, list(workers), np.array([outage]), 0)


def static(grid, start, goal):
    return StaticInfo(grid=grid, start=start, goal=goal, horizon=40, episode_seed=0)


def dev_scenarios(n=20):
    """``n`` development scenarios from different bases, covering every condition and p."""
    conditions = CONFIG.conditions()
    out = []
    for base_id in range(n):
        base = make_base(CONFIG, "dev", base_id)
        pattern, d = conditions[base_id % len(conditions)]
        p = CONFIG.p_grid[base_id % len(CONFIG.p_grid)]
        out.append(make_scenario_from_base(CONFIG, base, p, pattern, d))
    return out


DEV = dev_scenarios()
CONTROLLERS = (LastSeenAStar, PrivilegedAStar, FreezeHeuristic)


# --- A* ---


def test_astar_matches_bfs_on_dev_layouts():
    rng = np.random.default_rng(0)
    for sc in DEV:
        path = astar(sc.grid, sc.start, sc.goal)
        assert path is not None and len(path) - 1 == sc.shortest_path
        cells = free_cells(sc.grid)
        for _ in range(10):
            a, b = (
                tuple(int(x) for x in cells[i]) for i in rng.choice(len(cells), 2, replace=False)
            )
            path = astar(sc.grid, a, b)
            assert len(path) - 1 == shortest_path_length(sc.grid, a, b)


def test_astar_path_is_connected_and_avoids_cells():
    path = astar(LOOP, (1, 1), (1, 5), avoid={(1, 3)})
    assert path[0] == (1, 1) and path[-1] == (1, 5) and len(path) == 9
    assert (1, 3) not in path
    for a, b in zip(path[:-1], path[1:], strict=True):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 and LOOP.is_free(b)


def test_astar_ignores_the_start_and_fails_on_a_blocked_goal():
    assert astar(LOOP, (1, 1), (1, 5), avoid={(1, 1)}) == astar(LOOP, (1, 1), (1, 5))
    assert astar(LOOP, (1, 1), (1, 5), avoid={(1, 5)}) is None
    assert astar(LOOP, (1, 1), (1, 5), avoid={(1, 2), (2, 1)}) is None
    assert astar(LOOP, (1, 1), (1, 1)) == [(1, 1)]
    with pytest.raises(ValueError):
        astar(LOOP, (0, 0), (1, 5))


def test_astar_breaks_ties_the_same_way_every_time():
    open_map = GridMap.from_strings(["#######"] + ["#.....#"] * 5 + ["#######"])
    paths = {tuple(astar(open_map, (1, 1), (5, 5))) for _ in range(20)}
    assert len(paths) == 1


def test_first_and_next_action():
    assert first_action(None) is Action.WAIT
    assert first_action([(1, 1)]) is Action.WAIT
    assert first_action([(2, 2), (1, 2)]) is Action.N
    assert first_action([(2, 2), (3, 2)]) is Action.S
    assert first_action([(2, 2), (2, 3)]) is Action.E
    assert first_action([(2, 2), (2, 1)]) is Action.W
    assert next_action(LOOP, (1, 1), (1, 5), set()) is Action.E
    assert next_action(LOOP, (1, 1), (1, 5), {(1, 3)}) is Action.S
    # No path around the avoided cells: fall back to the static map.
    assert next_action(LOOP, (1, 1), (1, 5), {(1, 3), (3, 3)}) is Action.E


# --- last-seen A* ---


def test_last_seen_detours_around_a_seen_worker():
    ctrl = LastSeenAStar()
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    assert ctrl.act(observe(LOOP, (1, 1), (1, 5))) == Action.E
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    assert ctrl.act(observe(LOOP, (1, 1), (1, 5), [(1, 3)])) == Action.S


def test_last_seen_remembers_a_worker_until_its_cell_is_seen_empty():
    ctrl = LastSeenAStar()
    ctrl.reset(static(LONG, (1, 1), (1, 10)))
    assert ctrl.act(observe(LONG, (1, 1), (1, 10), [(1, 4)])) == Action.S
    # Seen from far away: (1, 4) is outside the window, so it keeps its value.
    ctrl.act(observe(LONG, (1, 8), (1, 10)))
    assert ctrl.last_seen[1, 4]
    # During an outage nothing changes either.
    ctrl.act(observe(LONG, (1, 1), (1, 10), [(1, 2)], outage=True))
    assert ctrl.last_seen[1, 4] and not ctrl.last_seen[1, 2]
    assert ctrl.act(observe(LONG, (1, 1), (1, 10), outage=True)) == Action.S
    # Back in the window and empty: forgotten.
    assert ctrl.act(observe(LONG, (1, 1), (1, 10))) == Action.E
    assert not ctrl.last_seen.any()


def test_last_seen_forgets_everything_on_reset():
    ctrl = LastSeenAStar()
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    ctrl.act(observe(LOOP, (1, 1), (1, 5), [(1, 3)]))
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    assert not ctrl.last_seen.any()


# --- privileged A* ---


def test_privileged_uses_the_true_positions():
    ctrl = PrivilegedAStar()
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    blind = observe(LOOP, (1, 1), (1, 5), [(1, 3)], outage=True)
    assert ctrl.act(blind, {"worker_positions": [(1, 3)]}) == Action.S
    assert ctrl.act(blind, {"worker_positions": [(3, 3)]}) == Action.E
    with pytest.raises(ValueError):
        ctrl.act(blind)


def test_only_privileged_a_star_is_privileged():
    assert [c.privileged for c in (LastSeenAStar(), PrivilegedAStar(), FreezeHeuristic())] == [
        False,
        True,
        False,
    ]


# --- freeze heuristic ---


def test_freeze_waits_during_an_outage_with_memory_unchanged():
    ctrl = FreezeHeuristic()
    ctrl.reset(static(LOOP, (1, 1), (1, 5)))
    assert ctrl.act(observe(LOOP, (1, 1), (1, 5), [(1, 3)])) == Action.S
    before = ctrl.last_seen
    for workers in ([], [(1, 2)], [(2, 1)]):
        assert ctrl.act(observe(LOOP, (1, 1), (1, 5), workers, outage=True)) == Action.WAIT
        assert np.array_equal(ctrl.last_seen, before)
    assert ctrl.act(observe(LOOP, (1, 1), (1, 5))) == Action.E


def test_freeze_waits_for_the_whole_outage_then_resumes():
    sc = make_scenario(
        ["#######", "#.....#", "#######"],
        (1, 1),
        (1, 5),
        pattern="consecutive",
        d=3,
        f=0.375,
        schedule=[False, True, True, True, False, False, False, False],
    )
    result, trace = run_episode(
        WarehouseEnv([sc]), FreezeHeuristic(), sc, method="freeze", record=True
    )
    assert [s.action for s in trace.steps] == [Action.E] + [Action.WAIT] * 3 + [Action.E] * 3
    assert [s.outage for s in trace.steps] == [False, True, True, True, False, False, False]
    assert result.outcome == "success" and result.steps == 7


# --- on real development scenarios ---


@pytest.mark.parametrize("make", CONTROLLERS, ids=lambda c: c.name)
def test_without_workers_every_reference_takes_a_shortest_path(make):
    env = WarehouseEnv(DEV)
    for sc in DEV:
        empty = dataclasses.replace(sc, scenario_id=f"{sc.scenario_id}-empty", workers=())
        result = run_episode(env, make(), empty, method=make.name)
        if make is FreezeHeuristic:
            # One wait per missing reading; heavy outages can run out the deadline.
            moves = t = 0
            while moves < sc.shortest_path and t < sc.horizon:
                moves += not sc.schedule[t]
                t += 1
            arrived = moves == sc.shortest_path
            assert result.outcome == ("success" if arrived else "deadline")
            assert result.steps == t
        else:
            assert result.outcome == "success"
            assert result.steps == sc.shortest_path


@pytest.mark.parametrize("make", CONTROLLERS, ids=lambda c: c.name)
def test_repeated_runs_take_the_same_actions(make):
    reused = make()  # a reused controller must behave like a fresh one
    for sc in DEV:
        runs = [
            run_episode(WarehouseEnv([sc]), ctrl, sc, method=make.name, record=True)[1]
            for ctrl in (make(), reused, reused)
        ]
        actions = [[s.action for s in trace.steps] for trace in runs]
        assert actions[0] == actions[1] == actions[2]


@pytest.mark.parametrize("make", CONTROLLERS, ids=lambda c: c.name)
def test_acting_before_reset_raises(make):
    for outage in (False, True):
        with pytest.raises(RuntimeError):
            make().act(observe(LOOP, (1, 1), (1, 5), outage=outage), {"worker_positions": []})


@pytest.mark.parametrize("make", CONTROLLERS, ids=lambda c: c.name)
def test_evaluation_is_reproducible(make):
    first = evaluate(make, DEV, method=make.name)
    second = evaluate(make, DEV, method=make.name)
    strip = [dataclasses.replace(r, wall_clock_s=0.0) for r in first]
    assert strip == [dataclasses.replace(r, wall_clock_s=0.0) for r in second]
    assert {r.outcome for r in first} <= {"success", "collision", "deadline"}
