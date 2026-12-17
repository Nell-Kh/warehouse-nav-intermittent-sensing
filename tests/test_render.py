"""Frames for figures and the demo video (ENV-8)."""

import numpy as np
import pytest

from whnav.env.grid import Action, GridMap
from whnav.env.observation import encode_observation
from whnav.env.render import render_frame
from whnav.env.scenario import make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.env.workers import Heading, WorkerState

LOOP = GridMap.from_strings(["#########", "#.......#", "#.#####.#", "#.......#", "#########"])
RED = np.array([214, 40, 40])
DARK_GREY = np.array([92, 92, 92])


def frame(workers=((1, 3),), outage=False, scores=None):
    obs = encode_observation(LOOP, (1, 1), (3, 7), list(workers), np.array([outage]), 0)
    return render_frame(LOOP, (1, 1), (3, 7), list(workers), obs, scores=scores)


def count_colour(img, rgb, tol=12):
    return int((np.abs(img.astype(int) - rgb).max(axis=-1) <= tol).sum())


def has_colour(img, rgb, tol=12):
    return count_colour(img, rgb, tol) > 0


def test_frame_is_an_rgb_image():
    img = frame()
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3


def test_frame_is_deterministic():
    assert np.array_equal(frame(), frame())


def test_outage_turns_the_window_red_and_hides_workers():
    on, off = frame(outage=False), frame(outage=True)
    assert not has_colour(on, RED) and has_colour(off, RED)
    # The worker in the window shows as a dark cell in the robot's view, only while sensing.
    # (a few dark-grey pixels also appear where shelf edges are smoothed)
    assert count_colour(on, DARK_GREY, tol=2) > count_colour(off, DARK_GREY, tol=2) + 200


def test_scores_add_a_panel():
    scores = np.zeros((LOOP.height, LOOP.width))
    scores[1, 3] = 0.9
    assert frame(scores=scores).shape[1] > frame().shape[1]


def test_env_renders_rgb_frames():
    sc = make_scenario([r for r in LOOP.to_strings()], (1, 1), (3, 7), p=1.0)
    env = WarehouseEnv([sc], render_mode="rgb_array")
    env.reset(options={"scenario": sc})
    first = env.render()
    env.step(2)
    assert first.dtype == np.uint8 and first.shape == env.render().shape
    assert not np.array_equal(first, env.render())


def test_render_before_reset_raises():
    with pytest.raises(RuntimeError):
        WarehouseEnv(
            [make_scenario(LOOP.to_strings(), (1, 1), (3, 7), p=1.0)], render_mode="rgb_array"
        ).render()


def test_a_collision_is_ringed_in_red():
    assert not has_colour(frame(workers=[(1, 3)]), RED)
    assert has_colour(frame(workers=[(1, 1)]), RED)  # same cell, inferred


def test_a_swap_collision_is_ringed_when_passed():
    # after a swap the robot and the worker stand in different cells
    obs = encode_observation(LOOP, (1, 2), (3, 7), [(1, 1)], np.array([False]), 0)
    assert not has_colour(render_frame(LOOP, (1, 2), (3, 7), [(1, 1)], obs), RED)
    assert has_colour(render_frame(LOOP, (1, 2), (3, 7), [(1, 1)], obs, collided=True), RED)
    # and an explicit False wins over a shared cell
    obs = encode_observation(LOOP, (1, 1), (3, 7), [(1, 1)], np.array([False]), 0)
    assert not has_colour(render_frame(LOOP, (1, 1), (3, 7), [(1, 1)], obs, collided=False), RED)


def test_env_rings_a_swap_collision():
    # the robot steps east into the worker's cell while the worker steps west into the robot's
    sc = make_scenario(
        LOOP.to_strings(), (1, 1), (3, 7), workers=[WorkerState((1, 2), Heading.W)], p=1.0
    )
    env = WarehouseEnv([sc], render_mode="rgb_array")
    env.reset(options={"scenario": sc})
    *_, info = env.step(int(Action.E))
    assert info["outcome"] == "collision" and info["robot"] != tuple(info["worker_positions"][0])
    assert has_colour(env.render(), RED)
