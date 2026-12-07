"""Unit and Gymnasium integration tests for the shared frame stack."""

from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest

from whnav.agents.frame_stack import FrameBuffer, FrameStack, Observation
from whnav.env.grid import Action
from whnav.env.scenario import make_scenario
from whnav.env.warehouse_env import WarehouseEnv

LAYOUT = (".....",) * 4


def _assert_frames(stacked: Observation, frames: list[Observation]) -> None:
    """Check both observation fields against explicit frame order."""
    for key in ("grid", "scalars"):
        np.testing.assert_array_equal(
            stacked[key], np.concatenate([frame[key] for frame in frames])
        )


def test_frame_stack_reset_and_step_match_the_declared_space() -> None:
    scenario = make_scenario(LAYOUT, (1, 1), (1, 4))
    with (
        closing(WarehouseEnv([scenario])) as raw_env,
        closing(FrameStack(WarehouseEnv([scenario]))) as env,
    ):
        first, raw_info = raw_env.reset(seed=0)
        stacked, info = env.reset(seed=0)
        assert info == raw_info
        assert stacked["grid"].shape == (24, 4, 5)
        assert stacked["scalars"].shape == (12,)
        assert all(array.dtype == np.float32 for array in stacked.values())
        assert env.observation_space.contains(stacked)
        _assert_frames(stacked, [first] * 4)

        second, *raw_transition = raw_env.step(Action.E)
        stacked, *transition = env.step(Action.E)
        assert transition == raw_transition
        assert env.observation_space.contains(stacked)
        _assert_frames(stacked, [first] * 3 + [second])

        reset, _ = env.reset()
        _assert_frames(reset, [first] * 4)


def test_frame_buffer_copies_frames_and_drops_the_oldest() -> None:
    buffer = FrameBuffer(k=2)
    frame = {"grid": np.zeros((6, 4, 5), np.float32), "scalars": np.zeros(3, np.float32)}
    first = {key: array.copy() for key, array in frame.items()}
    reset = buffer.reset(frame)
    _assert_frames(reset, [first, first])

    for array in frame.values():
        array.fill(0.25)
    second = {key: array.copy() for key, array in frame.items()}
    _assert_frames(buffer.push(frame), [first, second])

    for array in frame.values():
        array.fill(0.75)
    _assert_frames(buffer.push(frame), [second, frame])


def test_frame_buffer_requires_a_positive_stack_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        FrameBuffer(k=0)


def test_same_step_autoreset_resets_only_the_finished_stack() -> None:
    short = make_scenario(LAYOUT, (1, 1), (1, 2))
    long = make_scenario(LAYOUT, (1, 1), (1, 4))
    with closing(
        gym.vector.SyncVectorEnv(
            [
                lambda: FrameStack(WarehouseEnv([short])),
                lambda: FrameStack(WarehouseEnv([long])),
            ],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    ) as envs:
        before, _ = envs.reset(seed=0)
        after, _, terminated, truncated, info = envs.step(np.array([Action.E, Action.E]))

        np.testing.assert_array_equal(terminated, [True, False])
        np.testing.assert_array_equal(truncated, [False, False])
        np.testing.assert_array_equal(info["_final_obs"], [True, False])
        assert envs.observation_space.contains(after)
        for key in ("grid", "scalars"):
            np.testing.assert_array_equal(after[key][0], before[key][0])
            frame_size = before[key].shape[1] // 4
            np.testing.assert_array_equal(after[key][1, :-frame_size], before[key][1, frame_size:])
            terminal = info["final_obs"][0][key]
            np.testing.assert_array_equal(terminal[:-frame_size], before[key][0, frame_size:])
            assert not np.array_equal(terminal[-frame_size:], after[key][0, -frame_size:])
            assert not np.array_equal(after[key][1, -frame_size:], before[key][1, -frame_size:])
