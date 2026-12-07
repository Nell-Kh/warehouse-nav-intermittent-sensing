"""Perfect-foresight check for the calibration pilot (SPEC §9). Not a method.

Workers ignore the robot (SPEC §2.3), so a scenario fixes their whole trajectory.
Knowing it, a breadth-first search over (cell, time) with moves and waits finds
whether any robot path reaches the goal by the deadline without a collision
(same cell or swap, SPEC §2.4). If one exists, every collision in that scenario
was avoidable; the pilot uses this to tell "too crowded to solve" apart from
"solvable only with prediction".
"""

from collections import deque

import numpy as np

from whnav.env.grid import Action, Cell
from whnav.env.scenario import Scenario
from whnav.env.workers import step_workers
from whnav.planners.astar import first_action


def worker_trajectory(scenario: Scenario) -> list[list[Cell]]:
    """Worker positions at t = 0..T, exactly as the env produces them."""
    rng = np.random.default_rng(scenario.worker_seed)
    workers = list(scenario.workers)
    positions = [[w.pos for w in workers]]
    for _ in range(scenario.horizon):
        workers = step_workers(scenario.grid, workers, scenario.p, rng)
        positions.append([w.pos for w in workers])
    return positions


def foresight_plan(scenario: Scenario) -> list[Action] | None:
    """A shortest-time collision-free action sequence to the goal, or None if none exists."""
    positions = worker_trajectory(scenario)
    occupied = [set(cells) for cells in positions]
    grid, goal, horizon = scenario.grid, scenario.goal, scenario.horizon
    start = (scenario.start, 0)
    parent: dict[tuple[Cell, int], tuple[Cell, int]] = {}
    seen = {start}
    queue = deque([start])
    while queue:
        cell, t = queue.popleft()
        if cell == goal:
            states = [(cell, t)]
            while states[-1] in parent:
                states.append(parent[states[-1]])
            cells = [c for c, _ in reversed(states)]
            return [_action(a, b) for a, b in zip(cells[:-1], cells[1:], strict=True)]
        if t == horizon:
            continue
        for nxt in [cell, *grid.free_neighbors(cell)]:
            if nxt in occupied[t + 1]:
                continue  # same-cell collision
            if nxt != cell and any(
                before == nxt and after == cell
                for before, after in zip(positions[t], positions[t + 1], strict=True)
            ):
                continue  # swap collision
            state = (nxt, t + 1)
            if state not in seen:
                seen.add(state)
                parent[state] = (cell, t)
                queue.append(state)
    return None


def foresight_success(scenario: Scenario) -> bool:
    return foresight_plan(scenario) is not None


def _action(a: Cell, b: Cell) -> Action:
    return Action.WAIT if a == b else first_action([a, b])
