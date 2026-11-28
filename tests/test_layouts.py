import time

import numpy as np
import pytest

from whnav.env.grid import GridMap
from whnav.env.layouts import (
    count_intersections,
    generate_layout,
    layout_problems,
    layout_rng,
    make_layout,
)

SIZE = 15
IDS = range(60)


@pytest.fixture(scope="module")
def layouts():
    return [make_layout(i, SIZE, SIZE) for i in IDS]


# --- structure of generated layouts ---


def test_shape_and_outer_wall(layouts):
    for grid in layouts:
        b = grid.blocked
        assert b.shape == (SIZE, SIZE)
        assert b[0].all() and b[-1].all() and b[:, 0].all() and b[:, -1].all()


def test_ring_aisle_next_to_the_wall_is_free(layouts):
    for grid in layouts:
        b = grid.blocked
        assert not b[1, 1:-1].any() and not b[-2, 1:-1].any()
        assert not b[1:-1, 1].any() and not b[1:-1, -2].any()


def test_every_generated_layout_is_valid(layouts):
    for grid in layouts:
        assert layout_problems(grid) == []


def test_no_dead_ends_and_no_enclosed_cells(layouts):
    for grid in layouts:
        for r, c in zip(*np.nonzero(~grid.blocked), strict=True):
            assert len(grid.free_neighbors((int(r), int(c)))) >= 2


def test_shelves_lie_on_alternating_lines(layouts):
    # horizontal layouts keep odd rows free; transposed ones keep odd columns free
    horizontal = vertical = 0
    for grid in layouts:
        inner = grid.blocked[1:-1, 1:-1]
        rows_free = not inner[0::2].any()
        cols_free = not inner[:, 0::2].any()
        assert rows_free or cols_free
        horizontal += rows_free and not cols_free
        vertical += cols_free and not rows_free
    assert horizontal >= 15 and vertical >= 15  # about half of 60 each


def test_shelf_segments_have_length_2_to_4(layouts):
    for grid in layouts:
        inner = grid.blocked[1:-1, 1:-1]
        lines = inner if not inner[0::2].any() else inner.T
        for line in lines:
            runs = "".join("#" if x else "." for x in line).split(".")
            assert all(len(run) in (0, 2, 3, 4) for run in runs)


# --- determinism ---


def test_same_id_gives_the_same_layout():
    for i in (0, 7, 123):
        assert make_layout(i, SIZE, SIZE).to_strings() == make_layout(i, SIZE, SIZE).to_strings()


def test_ids_give_distinct_layouts(layouts):
    assert len({grid.to_strings() for grid in layouts[:20]}) >= 15


def test_layout_does_not_depend_on_generation_order():
    first = make_layout(5, SIZE, SIZE)
    for i in range(5):
        make_layout(i, SIZE, SIZE)
    assert make_layout(5, SIZE, SIZE).to_strings() == first.to_strings()


def test_layout_4_is_pinned():
    # Changing the generator silently invalidates every stored scenario and result.
    # If this fails on purpose, bump the scenario generator version (ENV-3).
    assert make_layout(4, SIZE, SIZE).to_strings() == (
        "###############",
        "#.............#",
        "#.###.###.###.#",
        "#.............#",
        "#..###.###.##.#",
        "#.............#",
        "#..###.####...#",
        "#.............#",
        "#.###.###.###.#",
        "#.............#",
        "#...###.###...#",
        "#.............#",
        "#..###.####...#",
        "#.............#",
        "###############",
    )


# --- other sizes and settings ---


@pytest.mark.parametrize("shape", [(15, 15), (11, 13), (13, 11), (9, 21), (7, 7)])
def test_non_square_and_small_grids(shape):
    for i in range(10):
        grid = make_layout(i, *shape)
        assert grid.blocked.shape == shape
        assert layout_problems(grid) == []


def test_drop_prob_zero_keeps_every_segment_and_more_drops_remove_shelves():
    full = sum(make_layout(i, SIZE, SIZE, drop_prob=0.0).blocked.sum() for i in range(20))
    sparse = sum(make_layout(i, SIZE, SIZE, drop_prob=0.6).blocked.sum() for i in range(20))
    assert sparse < full


@pytest.mark.parametrize(
    "kwargs",
    [{"shelf_len": (0, 3)}, {"shelf_len": (4, 2)}, {"drop_prob": 1.0}, {"drop_prob": -0.1}],
)
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        generate_layout(SIZE, SIZE, layout_rng(0), **kwargs)


def test_too_small_grid_raises():
    with pytest.raises(ValueError, match="too small"):
        generate_layout(5, 15, layout_rng(0))


def test_negative_layout_id_raises():
    with pytest.raises(ValueError):
        layout_rng(-1)


def test_gives_up_when_no_valid_layout_exists():
    with pytest.raises(RuntimeError, match="no valid"):
        generate_layout(7, 7, layout_rng(0), min_intersections=1000)


# --- validation on hand-made layouts ---


def problems(rows, **kw):
    return layout_problems(GridMap.from_strings(rows), **kw)


def test_validation_accepts_a_small_good_layout():
    rows = ["#####", "#...#", "#.#.#", "#...#", "#####"]
    assert problems(rows, min_intersections=0) == []
    assert count_intersections(GridMap.from_strings(rows)) == 0


def test_validation_counts_intersections():
    rows = ["#######", "#.....#", "#.#.#.#", "#.....#", "#######"]
    assert count_intersections(GridMap.from_strings(rows)) == 2
    assert problems(rows, min_intersections=3) == ["fewer than 3 intersections"]


def test_validation_reports_each_problem():
    assert "outer wall is not intact" in problems(["#.###", "#...#", "#.#.#", "#...#", "#####"])
    assert "no shelves" in problems(["####", "#..#", "#..#", "####"])
    split = ["#######", "#..#..#", "#..#..#", "#######"]
    assert "free cells are not all connected" in problems(split)
    enclosed = ["#######", "#.....#", "#.###.#", "#.#.#.#", "#.###.#", "#.....#", "#######"]
    found = problems(enclosed)
    assert "a free cell has no free neighbour" in found
    assert "free cells are not all connected" in found
    assert "no free cells" in problems(["###", "###", "###"])


# --- GridMap.to_strings ---


def test_to_strings_round_trip():
    rows = ("#####", "#..##", "#.#.#", "#####")
    assert GridMap.from_strings(list(rows)).to_strings() == rows


# --- speed ---


def test_generation_is_fast():
    start = time.perf_counter()
    for i in range(50):
        make_layout(1000 + i, SIZE, SIZE)
    assert time.perf_counter() - start < 2.0  # about 1 ms each; generous for CI
