"""Precompute worker movement for vectorized particle-filter updates."""

import numpy as np

from whnav.env.grid import GridMap
from whnav.env.workers import Heading, WorkerState, forward_options, legal_headings, neighbor
from whnav.env.workers import rule_heading as worker_rule_heading


class TransitionTables:
    """Worker movement indexed by flattened cell and incoming heading."""

    def __init__(self, grid: GridMap) -> None:
        """Use the simulator's rules to build the tables for one static map."""
        n_cells = grid.blocked.size
        n_headings = len(Heading)
        self._next_cell = np.full((n_cells, n_headings), -1, dtype=np.intp)
        self._initial_headings = np.zeros((n_cells, n_headings), dtype=np.intp)
        self._initial_count = np.zeros(n_cells, dtype=np.intp)
        self._decision = np.zeros((n_cells, n_headings), dtype=bool)
        self._rule = np.zeros((n_cells, n_headings), dtype=np.intp)
        self._options = np.zeros((n_cells, n_headings, n_headings), dtype=np.intp)
        self._option_count = np.ones((n_cells, n_headings), dtype=np.intp)
        for row, col in zip(*np.nonzero(~grid.blocked), strict=True):
            cell = (int(row), int(col))
            index = row * grid.width + col
            legal = legal_headings(grid, cell)
            if not legal:
                continue
            self._initial_headings[index, : len(legal)] = legal
            self._initial_count[index] = len(legal)
            for heading in legal:
                next_row, next_col = neighbor(cell, heading)
                self._next_cell[index, heading] = next_row * grid.width + next_col
            for heading in Heading:
                state = WorkerState(cell, heading)
                options = forward_options(grid, state)
                self._decision[index, heading] = options != [heading]
                self._rule[index, heading] = worker_rule_heading(grid, state)
                choices = options or [heading.back]
                self._options[index, heading, : len(choices)] = choices
                self._option_count[index, heading] = len(choices)

    @property
    def mobile_cells(self) -> np.ndarray:
        """Mask of cells from which a worker can make a legal move."""
        return self._initial_count > 0

    def sample_headings(self, cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw one legal heading per worker when introducing a new hypothesis."""
        indices = rng.integers(self._initial_count[cells])
        return self._initial_headings[cells, indices]

    def advance(
        self, cells: np.ndarray, headings: np.ndarray, p_hat: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Move all workers one step, returning new cells and headings."""
        random_move = self._decision[cells, headings] & (rng.random(cells.shape) >= p_hat)
        choices = rng.integers(self._option_count[cells, headings])
        next_headings = np.where(
            random_move, self._options[cells, headings, choices], self._rule[cells, headings]
        )
        return self._next_cell[cells, next_headings], next_headings
