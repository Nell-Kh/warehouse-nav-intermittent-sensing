"""Evaluation-time seeding and frame history tests."""

from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest
import torch

from whnav.agents.frame_stack import FrameStack
from whnav.agents.networks import ActorCritic
from whnav.agents.policy_controller import PolicyController
from whnav.agents.recurrent_ppo import RecurrentAgent
from whnav.env.grid import Action
from whnav.env.scenario import Scenario, make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo
from whnav.eval.runner import run_episode


@pytest.fixture
def scenario() -> Scenario:
    """Build a small episode independent of the experiment scenario data."""
    return make_scenario((".......",) * 7, (0, 0), (6, 6), scenario_id="policy-test")


@pytest.fixture
def model(scenario: Scenario) -> ActorCritic:
    """Initialize one reproducible policy for a four-frame observation."""
    with closing(FrameStack(WarehouseEnv([scenario]))) as env, torch.random.fork_rng():
        torch.manual_seed(7)
        return ActorCritic(env.observation_space, env.action_space.n)


def test_same_episode_and_weights_reproduce_sampled_actions(
    model: ActorCritic, scenario: Scenario
) -> None:
    controller = PolicyController(model)
    with closing(WarehouseEnv([scenario])) as env:
        _, first = run_episode(env, controller, scenario, method="ppo4", train_seed=7, record=True)
        _, second = run_episode(env, controller, scenario, method="ppo4", train_seed=7, record=True)

    actions = [step.action for step in first.steps]
    assert actions == [step.action for step in second.steps]
    assert len(set(actions)) > 1


def test_reset_restarts_the_history(model: ActorCritic, scenario: Scenario) -> None:
    static = StaticInfo(
        scenario.grid, scenario.start, scenario.goal, scenario.horizon, episode_seed=11
    )
    controller = PolicyController(model)
    with closing(WarehouseEnv([scenario])) as env:
        first, _ = env.reset(seed=0)
        second, *_ = env.step(Action.E)

    with patch.object(model, "get_action_and_value", wraps=model.get_action_and_value) as sample:
        controller.reset(static)
        controller.act(first)
        controller.act(second)
        controller.reset(static)
        controller.act(first)

    observed = [call.kwargs for call in sample.call_args_list]
    for key in ("grid", "scalars"):
        padded = torch.from_numpy(np.concatenate([first[key]] * 4)).unsqueeze(0)
        shifted = torch.from_numpy(np.concatenate([first[key]] * 3 + [second[key]])).unsqueeze(0)
        torch.testing.assert_close(observed[0][key], padded)
        torch.testing.assert_close(observed[1][key], shifted)
        torch.testing.assert_close(observed[2][key], padded)


def test_direct_calls_without_an_episode_seed_use_a_counter(
    model: ActorCritic, scenario: Scenario
) -> None:
    static = StaticInfo(scenario.grid, scenario.start, scenario.goal, scenario.horizon)
    controller = PolicyController(model)
    with closing(WarehouseEnv([scenario])) as env:
        obs, _ = env.reset(seed=0)

    with patch.object(model, "get_action_and_value", wraps=model.get_action_and_value) as sample:
        for seed in (0, 1):
            controller.reset(static)
            controller.act(obs)
            assert sample.call_args.kwargs["generator"].initial_seed() == seed


def test_recurrent_controller_carries_then_clears_state(scenario: Scenario) -> None:
    static = StaticInfo(
        scenario.grid, scenario.start, scenario.goal, scenario.horizon, episode_seed=11
    )
    with closing(WarehouseEnv([scenario])) as env:
        model = RecurrentAgent(env.observation_space, env.action_space.n)
        observation, _ = env.reset(seed=11)
    controller = PolicyController(model, method="rppo")
    with patch.object(model, "get_action_and_value", wraps=model.get_action_and_value) as sample:
        controller.reset(static)
        first_action = controller.act(observation)
        controller.act(observation)
        controller.reset(static)
        repeated_action = controller.act(observation)
    initial, carried, reset = [call.kwargs["lstm_state"] for call in sample.call_args_list]
    assert all(torch.count_nonzero(state) == 0 for state in (*initial, *reset))
    assert all(torch.count_nonzero(state) > 0 for state in carried)
    assert first_action == repeated_action
