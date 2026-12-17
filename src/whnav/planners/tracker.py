"""Belief over anonymous workers from the robot's observations (EVAL-6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from whnav.env.grid import GridMap
from whnav.env.observation import Channel, Scalar
from whnav.planners.transition_tables import TransitionTables


@dataclass(frozen=True)
class TrackerConfig:
    """Known worker count, training-fitted rule adherence and filter settings."""

    n_workers: int
    p_hat: float
    n_particles: int
    mismatch_probability: float

    def __post_init__(self) -> None:
        """Reject settings outside the range supported by the filter."""
        if self.n_workers < 0 or self.n_particles < 1:
            raise ValueError("worker count must be nonnegative and particle count must be positive")
        if not 0.0 <= self.p_hat <= 1.0:
            raise ValueError("p_hat must be in [0, 1]")
        if not 0.0 < self.mismatch_probability < 1.0:
            raise ValueError("mismatch probability must be in (0, 1)")


def load_tracker_config(path: str | Path) -> TrackerConfig:
    """Load the tracker settings from JSON."""
    return TrackerConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


class BeliefTracker:
    """Track the joint position and heading of all workers for one episode.

    Create a new tracker with the episode seed at reset. Feed it each raw
    observation once, starting with the observation before the first action.
    """

    def __init__(self, grid: GridMap, config: TrackerConfig, *, seed: int) -> None:
        self._shape = grid.blocked.shape
        self._n_cells = grid.blocked.size
        self._config = config
        self._tables = TransitionTables(grid)
        self._mobile = self._tables.mobile_cells
        self._seed = seed
        self._rng = np.random.default_rng([seed, 0])
        self._observations = 0
        self._particle_indices = np.arange(config.n_particles)
        self._weights = np.full(config.n_particles, 1.0 / config.n_particles)
        self._positions = np.empty((config.n_particles, config.n_workers), dtype=np.intp)
        self._headings = np.empty_like(self._positions)

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        """Advance one step, conditioning on visible cells only when the sensor is up."""
        valid = bool(obs["scalars"][Scalar.VALID])
        planes = obs["grid"]
        if not self._observations or valid:
            if valid:
                empty = planes[Channel.SEEN_EMPTY].ravel().astype(bool)
                seen_workers = np.flatnonzero(planes[Channel.SEEN_WORKER])
                unobserved = planes[Channel.NOT_OBSERVED].ravel().astype(bool)
                hidden = np.flatnonzero(unobserved & self._mobile)
            else:
                empty = np.zeros(self._n_cells, dtype=bool)
                seen_workers = np.empty(0, dtype=np.intp)
                hidden = np.flatnonzero(self._mobile)
            if len(seen_workers) > self._config.n_workers:
                raise ValueError("observation has more occupied cells than configured workers")
            candidates = hidden if hidden.size else seen_workers
            if not candidates.size and len(seen_workers) < self._config.n_workers:
                raise ValueError("no possible positions for the unobserved workers")

        if self._observations:
            self._positions, self._headings = self._tables.advance(
                self._positions, self._headings, self._config.p_hat, self._rng
            )
            if valid:
                self._condition(empty, seen_workers)
                self._repair(empty, seen_workers, candidates)
        else:
            self._positions[:, : len(seen_workers)] = seen_workers
            remaining = self._positions[:, len(seen_workers) :]
            remaining[:] = self._rng.choice(candidates, size=remaining.shape)
            self._headings = self._tables.sample_headings(self._positions, self._rng)
        self._observations += 1

    def occupancy_now(self) -> np.ndarray:
        """Return the current probability of at least one worker in each cell."""
        self._require_observation()
        return self._occupancy(self._positions)

    def occupancy_ahead(self, steps: int) -> np.ndarray:
        """Return occupancy maps for steps 1 through `steps`, without changing the belief."""
        self._require_observation()
        if steps < 0:
            raise ValueError("forecast steps must be nonnegative")
        # A separate stream keeps the belief independent of how often it is queried.
        rng = np.random.default_rng([self._seed, 1, self._observations])
        positions, headings = self._positions, self._headings
        forecast = np.empty((steps, *self._shape), dtype=float)
        for i in range(steps):
            positions, headings = self._tables.advance(positions, headings, self._config.p_hat, rng)
            forecast[i] = self._occupancy(positions)
        return forecast

    def _require_observation(self) -> None:
        if not self._observations:
            raise RuntimeError("observe the first reading before requesting occupancy")

    def _condition(self, empty: np.ndarray, seen_workers: np.ndarray) -> None:
        """Weight by mismatched visible cells and resample when the weights concentrate."""
        occupied = np.zeros((self._config.n_particles, self._n_cells), dtype=bool)
        occupied[self._particle_indices[:, None], self._positions] = True
        mismatches = np.count_nonzero(occupied[:, empty], axis=1)
        mismatches += np.count_nonzero(~occupied[:, seen_workers], axis=1)
        with np.errstate(divide="ignore"):
            log_weights = np.log(self._weights)
        log_weights += mismatches * np.log(self._config.mismatch_probability)
        weights = np.exp(log_weights - log_weights.max())
        self._weights = weights / weights.sum()

        count = self._config.n_particles
        if 1 / np.dot(self._weights, self._weights) < count / 2:
            points = (self._particle_indices + self._rng.random()) / count
            cumulative = np.cumsum(self._weights)
            cumulative[-1] = 1.0
            chosen = np.searchsorted(cumulative, points, side="right")
            self._positions = self._positions[chosen]
            self._headings = self._headings[chosen]
            self._weights.fill(1.0 / count)

    def _repair(self, empty: np.ndarray, seen_workers: np.ndarray, candidates: np.ndarray) -> None:
        """Restore visible constraints while retaining as many predicted workers as possible."""
        on_empty = empty[self._positions]
        reserved = np.zeros_like(on_empty)
        if seen_workers.size:
            matches = self._positions[:, :, None] == seen_workers
            explained = matches.any(axis=1)
            rows, observed = np.nonzero(explained)
            reserved[rows, matches.argmax(axis=1)[rows, observed]] = True
            for i, cell in enumerate(seen_workers):
                missing = np.flatnonzero(~explained[:, i])
                # Preserve every explained cell. Prefer moving workers already on empty cells.
                slots = np.where(reserved[missing], -1, on_empty[missing]).argmax(axis=1)
                self._positions[missing, slots] = cell
                self._headings[missing, slots] = self._tables.sample_headings(
                    self._positions[missing, slots], self._rng, after_move=True
                )
                reserved[missing, slots] = True
                on_empty[missing, slots] = False

        moved = self._rng.choice(candidates, size=np.count_nonzero(on_empty))
        self._positions[on_empty] = moved
        self._headings[on_empty] = self._tables.sample_headings(moved, self._rng, after_move=True)

    def _occupancy(self, positions: np.ndarray) -> np.ndarray:
        """Sum the weight of each occupied cell once per joint hypothesis."""
        ordered = np.sort(positions, axis=1)
        first = np.ones_like(ordered, dtype=bool)
        first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        rows = np.nonzero(first)[0]
        cells = ordered[first]
        probabilities = np.bincount(cells, weights=self._weights[rows], minlength=self._n_cells)
        certain = np.bincount(cells, minlength=self._n_cells) == self._config.n_particles
        return np.where(certain, 1.0, np.minimum(probabilities, 1.0)).reshape(self._shape)
