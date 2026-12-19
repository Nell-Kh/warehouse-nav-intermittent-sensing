"""Tests for LSTM episode boundaries and reproducible recurrent PPO updates."""

from collections.abc import Iterator
from contextlib import closing
from math import isfinite
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from whnav.agents.config import RecurrentPPOConfig, load_recurrent_config
from whnav.agents.ppo import make_demo_scenarios
from whnav.agents.recurrent_ppo import LSTMState, RecurrentAgent, train
from whnav.env.warehouse_env import WarehouseEnv


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread() -> Iterator[None]:
    """Keep the small recurrent sequences on one CPU thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def config() -> RecurrentPPOConfig:
    """Exercise two updates and minibatches containing two full environment sequences."""
    return RecurrentPPOConfig(
        total_timesteps=128, num_envs=4, num_steps=16, num_minibatches=2, update_epochs=2
    )


def test_recurrent_config_loads_project_defaults() -> None:
    config = load_recurrent_config(Path(__file__).parents[1] / "configs" / "rppo.json")

    assert config.method == "rppo"
    assert config.gamma == 0.99
    assert config.envs_per_batch * config.num_minibatches == config.num_envs


def test_recurrent_config_rejects_unequal_environment_minibatches() -> None:
    with pytest.raises(ValueError, match="num_envs must be divisible"):
        RecurrentPPOConfig(total_timesteps=48, num_envs=3, num_steps=8, num_minibatches=2)


def test_hidden_and_cell_are_zero_before_each_episode_starts() -> None:
    with closing(WarehouseEnv(make_demo_scenarios())) as env, torch.random.fork_rng():
        torch.manual_seed(7)
        agent = RecurrentAgent(env.observation_space, env.action_space.n)
        grid = torch.zeros(6, *env.observation_space["grid"].shape)
        scalars = torch.zeros(6, *env.observation_space["scalars"].shape)
    episode_starts = torch.tensor([[True, False], [False, True], [True, False]])
    hidden, cell = agent.initial_state(num_envs=2)
    hidden.fill_(0.5)
    cell.fill_(1.0)
    received: list[LSTMState] = []

    def record_state(_module: nn.Module, inputs: tuple[Tensor, LSTMState]) -> None:
        received.append(inputs[1])

    with agent.lstm.register_forward_pre_hook(record_state), torch.no_grad():
        features, _ = agent.get_states(grid, scalars, (hidden, cell), episode_starts)

    assert features.shape == (6, 128)
    for state, starts in zip(received, episode_starts, strict=True):
        for component in state:
            reset_state = component[:, starts]
            assert torch.equal(reset_state, torch.zeros_like(reset_state))
    assert torch.equal(received[0][0][:, 1], hidden[:, 1])
    assert torch.equal(received[0][1][:, 1], cell[:, 1])


def test_recurrent_ppo_trains_on_demo_scenarios(config: RecurrentPPOConfig) -> None:
    result = train(config, make_demo_scenarios())

    assert result.env_steps == config.total_timesteps
    assert len(result.updates) == 2
    assert result.episode_outcomes
    assert result.episode_outcomes.keys() <= {"success", "collision", "deadline"}
    for update in result.updates:
        assert all(
            isfinite(value)
            for value in (update.policy_loss, update.value_loss, update.entropy, update.approx_kl)
        )


def test_recurrent_ppo_reproduces_cpu_updates(config: RecurrentPPOConfig) -> None:
    scenarios = make_demo_scenarios()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        first = train(config, scenarios, device="cpu")
        second = train(config, scenarios, device="cpu")
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    assert first.updates == second.updates
    assert first.episode_outcomes == second.episode_outcomes
