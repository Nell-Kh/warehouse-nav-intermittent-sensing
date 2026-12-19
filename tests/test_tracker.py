"""Worker transition and anonymous occupancy tracking tests (EVAL-6)."""

from pathlib import Path

import numpy as np
import pytest

from whnav.env.grid import Cell, GridMap
from whnav.env.observation import encode_observation
from whnav.env.workers import Heading, WorkerState, legal_headings, neighbor, next_heading
from whnav.planners.tracker import BeliefTracker, TrackerConfig, load_tracker_config
from whnav.planners.transition_tables import TransitionTables


def _tracker(grid: GridMap, n_workers: int, p_hat: float = 1.0) -> BeliefTracker:
    config = TrackerConfig(n_workers, p_hat, n_particles=300, mismatch_probability=0.001)
    return BeliefTracker(grid, config, seed=742)


def _reading(
    grid: GridMap, robot: Cell, workers: list[Cell], *, outage: bool = False
) -> dict[str, np.ndarray]:
    return encode_observation(grid, robot, robot, workers, np.array([outage]), 0)


def test_transition_tables_match_deterministic_worker_moves() -> None:
    grid = GridMap.from_strings(["##.##", "#...#", "#.#.#", "#...#", "#####"])
    rng = np.random.default_rng(415)
    cells, headings, expected_cells, expected_headings = [], [], [], []
    for row in range(grid.height):
        for col in range(grid.width):
            cell = (row, col)
            if not grid.is_free(cell) or not legal_headings(grid, cell):
                continue
            for heading in Heading:
                expected = next_heading(grid, WorkerState((row, col), heading), 1.0, rng)
                next_row, next_col = neighbor((row, col), expected)
                cells.append(row * grid.width + col)
                headings.append(heading)
                expected_cells.append(next_row * grid.width + next_col)
                expected_headings.append(expected)
    actual_cells, actual_headings = TransitionTables(grid).advance(
        np.array(cells), np.array(headings), 1.0, rng
    )
    np.testing.assert_array_equal(actual_cells, expected_cells)
    np.testing.assert_array_equal(actual_headings, expected_headings)


def test_transition_tables_match_stochastic_worker_move_frequencies() -> None:
    grid = GridMap.from_strings(["...", "...", "..."])
    size = 24_000
    p_hat = 0.6
    cells = np.full((size, 1), 4)
    headings = np.full_like(cells, Heading.N)
    _, actual = TransitionTables(grid).advance(cells, headings, p_hat, np.random.default_rng(11))
    state = WorkerState((1, 1), Heading.N)
    rng = np.random.default_rng(12)
    expected = [next_heading(grid, state, p_hat, rng) for _ in range(size)]
    actual_frequencies = np.bincount(actual.ravel(), minlength=4) / size
    expected_frequencies = np.bincount(expected, minlength=4) / size
    np.testing.assert_allclose(actual_frequencies, expected_frequencies, atol=0.015)
    assert actual_frequencies[Heading.S] == 0.0


def test_full_visibility_predicts_the_next_worker_cells() -> None:
    grid = GridMap.from_strings(["#####", "#...#", "#####", "#...#", "#####"])
    tracker = _tracker(grid, n_workers=2)
    workers = [(1, 1), (3, 1)]
    tracker.observe(_reading(grid, (1, 3), workers))

    expected = np.zeros(grid.blocked.shape)
    expected[1, 2] = expected[3, 2] = 1.0
    np.testing.assert_array_equal(tracker.occupancy_ahead(1)[0], expected)

    tracker.observe(_reading(grid, (1, 3), [(1, 2), (3, 2)]))
    np.testing.assert_array_equal(tracker.occupancy_now(), expected)
    expected = np.zeros(grid.blocked.shape)
    expected[1, 3] = expected[3, 3] = 1.0
    np.testing.assert_array_equal(tracker.occupancy_ahead(1)[0], expected)


def test_outage_spreads_occupancy_and_forecasts_do_not_change_tracking() -> None:
    grid = GridMap.from_strings(["#####", "#...#", "#...#", "#...#", "#####"])
    tracker = _tracker(grid, n_workers=1, p_hat=0.6)
    reference = _tracker(grid, n_workers=1, p_hat=0.6)
    reading = _reading(grid, (3, 3), [(2, 2)])
    tracker.observe(reading)
    reference.observe(reading)
    before = tracker.occupancy_now()

    forecast = tracker.occupancy_ahead(4)
    np.testing.assert_array_equal(forecast[:1], tracker.occupancy_ahead(1))
    np.testing.assert_array_equal(tracker.occupancy_now(), before)

    tracker.observe(_reading(grid, (3, 3), [(1, 2)], outage=True))
    reference.observe(_reading(grid, (3, 3), [(2, 1)], outage=True))
    after = tracker.occupancy_now()
    np.testing.assert_array_equal(after, reference.occupancy_now())
    assert np.count_nonzero(after) == 4
    assert after.sum() == pytest.approx(1.0)
    assert not after[grid.blocked].any()


def test_first_reading_can_be_missing() -> None:
    grid = GridMap.from_strings(["#####", "#...#", "#...#", "#...#", "#####"])
    tracker = _tracker(grid, n_workers=1)
    tracker.observe(_reading(grid, (3, 3), [(2, 2)], outage=True))
    occupancy = tracker.occupancy_now()
    assert np.count_nonzero(occupancy) == 9
    assert occupancy.sum() == pytest.approx(1.0)


def test_repair_uses_union_of_occupied_cells_and_can_stack_workers() -> None:
    grid = GridMap.from_strings(["#####", "#...#", "#####"])
    tracker = _tracker(grid, n_workers=2)
    tracker.observe(_reading(grid, (1, 3), [(1, 1), (1, 1)]))
    assert tracker.occupancy_now().sum() == 1.0
    assert tracker.occupancy_ahead(1)[0, 1, 2] == 1.0

    tracker.observe(_reading(grid, (1, 3), [(1, 1), (1, 2)]))
    occupancy = tracker.occupancy_now()
    assert occupancy[1, 1] == occupancy[1, 2] == 1.0
    assert occupancy.sum() == 2.0

    tracker.observe(_reading(grid, (1, 3), [(1, 1), (1, 1)]))
    occupancy = tracker.occupancy_now()
    assert occupancy[1, 1] == 1.0
    assert occupancy.sum() == 1.0


def test_repaired_worker_heading_can_have_arrived_from_an_adjacent_cell() -> None:
    grid = GridMap.from_strings(["#######", "#.....#", "###.###", "#######"])
    tracker = _tracker(grid, n_workers=1)
    tracker.observe(_reading(grid, (1, 4), [(1, 1)]))
    tracker.observe(_reading(grid, (1, 4), [(1, 3)]))

    # At this T-junction every incoming heading follows the rule east or west.
    forecast = tracker.occupancy_ahead(1)[0]
    assert forecast[2, 3] == 0.0
    assert forecast[1, 2] > 0.0
    assert forecast[1, 4] > 0.0
    assert forecast.sum() == pytest.approx(1.0)


def test_zero_workers_and_forecast_before_initialization() -> None:
    grid = GridMap.from_strings([".."])
    tracker = _tracker(grid, n_workers=0)
    with pytest.raises(RuntimeError, match="first reading"):
        tracker.occupancy_ahead(1)
    tracker.observe(_reading(grid, (0, 0), []))
    np.testing.assert_array_equal(tracker.occupancy_now(), np.zeros((1, 2)))
    np.testing.assert_array_equal(tracker.occupancy_ahead(3), np.zeros((3, 1, 2)))


def test_load_tracker_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_tracker_config(root / "configs/planner_tracker.json")
    assert config == TrackerConfig(4, 0.758, 300, 0.001)
