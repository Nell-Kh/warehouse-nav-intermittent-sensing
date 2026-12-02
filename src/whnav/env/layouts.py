"""Warehouse layout generator (SPEC §2.1).

A layout is a fixed-size grid with an outer wall and rows of shelves:

- shelf rows alternate with one-cell aisles (rows 2, 4, ... hold shelves);
- on a shelf row, segments of 2-4 shelf cells are separated by one-cell gaps
  (cross-aisles), starting at a random offset;
- each segment is removed with a small probability, which opens a few wider areas;
- the cells next to the outer wall always stay free, so a ring aisle surrounds
  the shelves;
- half of the layouts are transposed, so their main aisles run vertically.

Every layout is validated: connected, no enclosed cell, and enough
intersections for the workers' turn rule to matter. A layout is a pure
function of ``(layout_id, height, width)`` and the generator settings, so it is
identical on every machine.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from whnav.env.grid import GridMap

MASTER_SEED = 20261105
"""Root seed of every generated layout and scenario in the project."""

LAYOUT_STREAM = 1
"""Second key of the layout seed sequence; other generators use other keys."""

MAX_TRIES = 100


def layout_rng(layout_id: int) -> np.random.Generator:
    """Generator dedicated to one layout id."""
    if layout_id < 0:
        raise ValueError(f"layout_id must be >= 0, got {layout_id}")
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, LAYOUT_STREAM, layout_id]))


def generate_layout(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    shelf_len: tuple[int, int] = (2, 4),
    drop_prob: float = 0.15,
    min_intersections: int = 4,
) -> GridMap:
    """Draw a valid layout of shape ``(height, width)``, outer wall included.

    Resamples until :func:`layout_problems` finds nothing, and raises
    ``RuntimeError`` after ``MAX_TRIES`` failed draws.
    """
    low, high = shelf_len
    if not 1 <= low <= high:
        raise ValueError(f"shelf_len must satisfy 1 <= min <= max, got {shelf_len}")
    if not 0.0 <= drop_prob < 1.0:
        raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
    if min(height, width) < low + 4:
        raise ValueError(
            f"grid {height}x{width} is too small: each side needs at least {low + 4} cells"
        )
    for _ in range(MAX_TRIES):
        transpose = bool(rng.random() < 0.5)
        rows, cols = (width, height) if transpose else (height, width)
        blocked = _shelf_rows(rows, cols, rng, low, high, drop_prob)
        grid = GridMap(blocked.T.copy() if transpose else blocked)
        if not layout_problems(grid, min_intersections=min_intersections):
            return grid
    raise RuntimeError(f"no valid {height}x{width} layout found in {MAX_TRIES} tries")


def make_layout(layout_id: int, height: int, width: int, **settings: object) -> GridMap:
    """The layout with this id: ``generate_layout`` driven by ``layout_rng(layout_id)``."""
    return generate_layout(height, width, layout_rng(layout_id), **settings)


def _shelf_rows(
    height: int, width: int, rng: np.random.Generator, low: int, high: int, drop_prob: float
) -> np.ndarray:
    """Outer wall plus horizontal shelf segments on rows 2, 4, ..., ``height - 3``."""
    blocked = np.zeros((height, width), dtype=bool)
    blocked[0, :] = blocked[-1, :] = True
    blocked[:, 0] = blocked[:, -1] = True
    last_col = width - 3  # column width-2 stays free: the ring aisle
    for row in range(2, height - 2, 2):
        col = 2 + int(rng.integers(0, 3))
        while col + low - 1 <= last_col:
            length = min(int(rng.integers(low, high + 1)), last_col - col + 1)
            if rng.random() >= drop_prob:
                blocked[row, col : col + length] = True
            col += length + 1
    return blocked


def count_intersections(grid: GridMap) -> int:
    """Number of free cells with at least three free neighbours."""
    free = ~grid.blocked
    return sum(
        len(grid.free_neighbors((int(r), int(c)))) >= 3
        for r, c in zip(*np.nonzero(free), strict=True)
    )


def layout_problems(grid: GridMap, *, min_intersections: int = 4) -> list[str]:
    """Reasons a layout is unusable; an empty list means it is valid.

    Checks: an intact outer wall, at least one shelf inside it, every free cell
    reachable from every other, no free cell without a free neighbour (a
    worker there could not move), and at least ``min_intersections``
    intersections (otherwise the turn rule never matters).
    """
    blocked = grid.blocked
    problems: list[str] = []
    if not (
        blocked[0].all() and blocked[-1].all() and blocked[:, 0].all() and blocked[:, -1].all()
    ):
        problems.append("outer wall is not intact")
    if not blocked[1:-1, 1:-1].any():
        problems.append("no shelves")
    free_cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(~blocked), strict=True)]
    if not free_cells:
        return [*problems, "no free cells"]
    if any(not grid.free_neighbors(cell) for cell in free_cells):
        problems.append("a free cell has no free neighbour")
    seen = {free_cells[0]}
    queue = deque(seen)
    while queue:
        for nxt in grid.free_neighbors(queue.popleft()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    if len(seen) != len(free_cells):
        problems.append("free cells are not all connected")
    if count_intersections(grid) < min_intersections:
        problems.append(f"fewer than {min_intersections} intersections")
    return problems
