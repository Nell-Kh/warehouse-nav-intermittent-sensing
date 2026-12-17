"""Verify paired initial weights, scenario order and the zero-weight ablation."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from whnav.agents.config import RecurrentPPOConfig
from whnav.agents.policy_controller import PolicyController
from whnav.agents.ppo import make_demo_scenarios
from whnav.agents.recurrent_ppo import build_recurrent_agent, train
from whnav.env.scenario import make_scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import StaticInfo


def test_auxiliary_init_and_zero_weight_reproduce_method_two() -> None:
    scenarios = make_demo_scenarios()
    shared = RecurrentPPOConfig(total_timesteps=64, num_envs=2, num_steps=16, num_minibatches=2)
    auxiliary = replace(shared, method="rppo_aux", lam=0.0, pos_weight=37.9)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with closing(WarehouseEnv(scenarios)) as env:
            base = build_recurrent_agent(shared, env.observation_space, env.action_space.n)
            aux = build_recurrent_agent(auxiliary, env.observation_space, env.action_space.n)
        for key, value in base.state_dict().items():
            assert torch.equal(value, aux.state_dict()[key])

        order = []
        original_reset = WarehouseEnv.reset

        def record_reset(env, *args, **kwargs):
            obs, info = original_reset(env, *args, **kwargs)
            order.append(info["scenario_id"])
            return obs, info

        with patch.object(WarehouseEnv, "reset", record_reset):
            first = train(shared, scenarios)
            first_order = order.copy()
            order.clear()
            second = train(auxiliary, scenarios)
        assert len(first.updates) == len(second.updates) == 2
        assert order == first_order and len(order) >= 2
        for key, value in first.agent.state_dict().items():
            torch.testing.assert_close(value, second.agent.state_dict()[key], atol=1e-6, rtol=0)
    finally:
        torch.set_num_threads(previous_threads)


def test_observe_retains_scores_without_choosing_actions() -> None:
    scenario = make_scenario((".......",) * 7, (0, 0), (6, 6), scenario_id="edge-case")
    config = RecurrentPPOConfig(method="rppo_aux")
    with closing(WarehouseEnv([scenario])) as env:
        agent = build_recurrent_agent(config, env.observation_space, env.action_space.n)
        obs, _ = env.reset()
    controller = PolicyController(agent, method="rppo_aux")
    static = StaticInfo(scenario.grid, scenario.start, scenario.goal, scenario.horizon, 1)
    controller.reset(static)
    with patch.object(agent, "score_actions", side_effect=AssertionError("observe sampled")):
        controller.observe(obs)
        first = controller.last_occupancy_scores()
        controller.observe(obs)
        second = controller.last_occupancy_scores()
        controller.reset(static)
        controller.observe(obs)
        repeated = controller.last_occupancy_scores()
    assert first.shape == (9, 9)
    assert np.isnan(first[:4]).all() and np.isnan(first[:, :4]).all()
    assert ((first[4:, 4:] >= 0) & (first[4:, 4:] <= 1)).all()
    assert not np.array_equal(first[4:, 4:], second[4:, 4:])
    np.testing.assert_array_equal(first, repeated)
