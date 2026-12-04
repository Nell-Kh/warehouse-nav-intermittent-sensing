"""Grid A* for the reference controllers (SPEC §3).

4-connected moves with unit cost and the Manhattan heuristic. Heap entries are
``(f, h, counter, cell)`` and neighbours are expanded in the fixed N, S, E, W
order, so ties break the same way on every run.
"""

import heapq
from collections.abc import Collection

from whnav.env.grid import ACTION_DELTAS, Action, Cell, GridMap


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(
    grid: GridMap, start: Cell, goal: Cell, avoid: Collection[Cell] = frozenset()
) -> list[Cell] | None:
    """Shortest path from ``start`` to ``goal`` inclusive, or None if there is none.

    Cells in ``avoid`` count as blocked, except ``start``: the robot is already there.
    """
    for name, cell in (("start", start), ("goal", goal)):
        if not grid.is_free(cell):
            raise ValueError(f"{name} {cell} is not a free cell")
    blocked = set(avoid) - {start}
    if goal in blocked:
        return None

    counter = 0
    h0 = manhattan(start, goal)
    frontier = [(h0, h0, counter, start)]
    cost = {start: 0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    while frontier:
        _, _, _, cell = heapq.heappop(frontier)
        if cell == goal:
            path = [cell]
            while cell in parent:
                cell = parent[cell]
                path.append(cell)
            return path[::-1]
        if cell in closed:
            continue
        closed.add(cell)
        for nxt in grid.free_neighbors(cell):
            if nxt in blocked or nxt in closed:
                continue
            g = cost[cell] + 1
            if g < cost.get(nxt, g + 1):
                cost[nxt] = g
                parent[nxt] = cell
                h = manhattan(nxt, goal)
                counter += 1
                heapq.heappush(frontier, (g + h, h, counter, nxt))
    return None


def first_action(path: list[Cell] | None) -> Action:
    """The move from ``path[0]`` to ``path[1]``; WAIT for no path or a one-cell path."""
    if path is None or len(path) < 2:
        return Action.WAIT
    (r0, c0), (r1, c1) = path[0], path[1]
    step = (r1 - r0, c1 - c0)
    for action, delta in ACTION_DELTAS.items():
        if delta == step and action is not Action.WAIT:
            return action
    raise ValueError(f"cells {path[0]} and {path[1]} are not neighbours")


def next_action(grid: GridMap, robot: Cell, goal: Cell, avoid: Collection[Cell]) -> Action:
    """First move of a path that avoids ``avoid``; without one, of a path on the static map."""
    path = astar(grid, robot, goal, avoid)
    if path is None:
        path = astar(grid, robot, goal)
    return first_action(path)
