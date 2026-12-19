# Recurrent rollouts and sequence minibatching are adapted from CleanRL:
# cleanrl/ppo_atari_lstm.py at 004f8a086a892a2a180f4dd332b90d83a968aa7a.
# Copyright (c) 2019 CleanRL developers. See the MIT license notice in ppo.py.
"""Recurrent PPO for dictionary warehouse observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from functools import partial
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from whnav.agents.config import RecurrentPPOConfig
from whnav.agents.networks import Encoder, layer_init
from whnav.agents.ppo import (
    PPOUpdate,
    TrainingResult,
    UpdateCallback,
    _Batch,
    _gae,
    _obs_tensors,
    _ppo_loss,
)
from whnav.env.scenario import Scenario
from whnav.env.warehouse_env import WarehouseEnv

LSTMState = tuple[Tensor, Tensor]


class RecurrentAgent(nn.Module):
    """Shared warehouse encoder, LSTM, and categorical actor and critic heads."""

    def __init__(self, observation_space: gym.spaces.Dict, num_actions: int) -> None:
        super().__init__()
        grid_shape = observation_space["grid"].shape
        (n_scalars,) = observation_space["scalars"].shape
        encoder_size, hidden_size = 256, 128
        self.encoder = Encoder(grid_shape, n_scalars, encoder_size)
        self.lstm = nn.LSTM(encoder_size, hidden_size)
        nn.init.orthogonal_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        nn.init.zeros_(self.lstm.bias_ih_l0)
        nn.init.zeros_(self.lstm.bias_hh_l0)
        self.actor = layer_init(nn.Linear(hidden_size, num_actions), std=0.01)
        self.critic = layer_init(nn.Linear(hidden_size, 1), std=1.0)

    def initial_state(self, num_envs: int) -> LSTMState:
        """Create zero hidden and cell states on the policy's device."""
        shape = (self.lstm.num_layers, num_envs, self.lstm.hidden_size)
        weight = self.lstm.weight_hh_l0
        return weight.new_zeros(shape), weight.new_zeros(shape)

    def get_states(
        self, grid: Tensor, scalars: Tensor, lstm_state: LSTMState, done: Tensor
    ) -> tuple[Tensor, LSTMState]:
        """Unroll time-major observations, resetting each environment before its first frame."""
        encoded = self.encoder(grid, scalars)
        num_envs = lstm_state[0].shape[1]
        sequence = encoded.reshape(-1, num_envs, self.lstm.input_size)
        episode_starts = done.reshape(-1, num_envs).to(dtype=encoded.dtype)
        outputs = []
        for features, starts in zip(sequence, episode_starts, strict=True):
            keep = (1.0 - starts).view(1, num_envs, 1)
            state_in = (keep * lstm_state[0], keep * lstm_state[1])
            output, lstm_state = self.lstm(features.unsqueeze(0), state_in)
            outputs.append(output)
        return torch.cat(outputs, dim=0).flatten(0, 1), lstm_state

    def get_value(
        self, grid: Tensor, scalars: Tensor, lstm_state: LSTMState, done: Tensor
    ) -> Tensor:
        """Estimate the value without changing the caller's recurrent state."""
        features, _ = self.get_states(grid, scalars, lstm_state, done)
        return self.critic(features).squeeze(-1)

    def get_action_and_value(
        self,
        grid: Tensor,
        scalars: Tensor,
        lstm_state: LSTMState,
        done: Tensor,
        action: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, LSTMState]:
        """Sample or score actions and return the advanced LSTM state."""
        features, lstm_state = self.get_states(grid, scalars, lstm_state, done)
        policy = Categorical(logits=self.actor(features))
        if action is None:
            if generator is None:
                raise ValueError("sampling actions requires a torch.Generator")
            action = torch.multinomial(policy.probs, 1, generator=generator).squeeze(-1)
        value = self.critic(features).squeeze(-1)
        return action, policy.log_prob(action), policy.entropy(), value, lstm_state


def train(
    config: RecurrentPPOConfig,
    scenarios: Sequence[Scenario],
    *,
    device: str | torch.device = "cpu",
    on_update: UpdateCallback | None = None,
) -> TrainingResult[RecurrentAgent]:
    """Train recurrent PPO on a pool of same-sized WarehouseEnv scenarios."""
    start = perf_counter()
    device = torch.device(device)
    with closing(
        gym.vector.SyncVectorEnv(
            [partial(WarehouseEnv, scenarios) for _ in range(config.num_envs)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    ) as envs:
        with torch.random.fork_rng():
            torch.manual_seed(config.seed)
            agent = RecurrentAgent(envs.single_observation_space, envs.single_action_space.n)
        agent.to(device)
        updates, outcomes = _train(config, envs, agent, device, on_update)
    return TrainingResult(agent, tuple(updates), dict(outcomes), perf_counter() - start)


def _train(
    config: RecurrentPPOConfig,
    envs: gym.vector.SyncVectorEnv,
    agent: RecurrentAgent,
    device: torch.device,
    on_update: UpdateCallback | None,
) -> tuple[list[PPOUpdate], Counter[str]]:
    """Collect time-major rollouts with the recurrent state carried between updates."""
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)
    shuffle_rng = np.random.default_rng(config.seed)
    action_rng = torch.Generator(device=device).manual_seed(config.seed)
    shape = (config.num_steps, config.num_envs)
    obs = {
        key: torch.empty((*shape, *space.shape), dtype=torch.float32, device=device)
        for key, space in envs.single_observation_space.items()
    }
    actions = torch.empty(shape, dtype=torch.long, device=device)
    logprobs = torch.empty(shape, dtype=torch.float32, device=device)
    rewards = torch.empty_like(logprobs)
    values = torch.empty_like(logprobs)
    dones = torch.empty_like(logprobs)
    updates: list[PPOUpdate] = []
    outcomes: Counter[str] = Counter()
    initial_obs, _ = envs.reset(seed=config.seed)
    next_obs = _obs_tensors(initial_obs, device)
    next_done = torch.zeros(config.num_envs, dtype=torch.float32, device=device)
    lstm_state = agent.initial_state(config.num_envs)

    for iteration in range(config.num_updates):
        initial_lstm_state = (lstm_state[0].clone(), lstm_state[1].clone())
        if config.anneal_lr:
            fraction = 1.0 - iteration / config.num_updates
            optimizer.param_groups[0]["lr"] = fraction * config.learning_rate

        for step in range(config.num_steps):
            for key, buffer in obs.items():
                buffer[step] = next_obs[key]
            dones[step] = next_done
            with torch.no_grad():
                action, logprob, _, value, lstm_state = agent.get_action_and_value(
                    **next_obs, lstm_state=lstm_state, done=next_done, generator=action_rng
                )
            actions[step], logprobs[step], values[step] = action, logprob, value

            observation, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            if truncated.any():
                raise RuntimeError("WarehouseEnv episodes must end in a true termination")
            rewards[step] = torch.as_tensor(reward, device=device)
            next_obs = _obs_tensors(observation, device)
            next_done = torch.as_tensor(terminated, dtype=torch.float32, device=device)
            if "final_info" in infos:
                final_info = infos["final_info"]
                outcomes.update(final_info["outcome"][final_info["_outcome"]])

        with torch.no_grad():
            next_value = agent.get_value(**next_obs, lstm_state=lstm_state, done=next_done)
            advantages = _gae(config, rewards, values, dones, next_value, next_done)
        batch = _Batch(
            obs={key: buffer.flatten(0, 1) for key, buffer in obs.items()},
            actions=actions.flatten(),
            logprobs=logprobs.flatten(),
            advantages=advantages.flatten(),
            returns=(advantages + values).flatten(),
            values=values.flatten(),
        )
        env_steps = (iteration + 1) * config.batch_size
        updates.append(
            _optimize(
                config,
                agent,
                optimizer,
                batch,
                dones.flatten(),
                initial_lstm_state,
                shuffle_rng,
                env_steps,
            )
        )
        if on_update is not None:
            on_update(agent, updates[-1])
    return updates, outcomes


def _optimize(
    config: RecurrentPPOConfig,
    agent: RecurrentAgent,
    optimizer: torch.optim.Optimizer,
    batch: _Batch,
    dones: Tensor,
    initial_lstm_state: LSTMState,
    shuffle_rng: np.random.Generator,
    env_steps: int,
) -> PPOUpdate:
    """Shuffle environment columns while preserving their time order and initial state."""
    device = batch.actions.device
    flat_indices = torch.arange(config.batch_size, device=device).reshape(
        config.num_steps, config.num_envs
    )
    metrics: list[Tensor] = []
    for _ in range(config.update_epochs):
        env_indices = shuffle_rng.permutation(config.num_envs)
        for start in range(0, config.num_envs, config.envs_per_batch):
            columns = torch.as_tensor(
                env_indices[start : start + config.envs_per_batch], device=device
            )
            mb = flat_indices.index_select(1, columns).flatten()
            lstm_state = (
                initial_lstm_state[0].index_select(1, columns),
                initial_lstm_state[1].index_select(1, columns),
            )
            _, logprob, entropy, value, _ = agent.get_action_and_value(
                batch.obs["grid"][mb],
                batch.obs["scalars"][mb],
                lstm_state,
                dones[mb],
                batch.actions[mb],
            )
            loss, diagnostics = _ppo_loss(
                config,
                logprob,
                entropy,
                value,
                old_logprob=batch.logprobs[mb],
                old_value=batch.values[mb],
                advantages=batch.advantages[mb],
                returns=batch.returns[mb],
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()
            metrics.append(diagnostics)

        if config.target_kl is not None and diagnostics[-1].item() > config.target_kl:
            break

    policy_loss, value_loss, entropy, approx_kl = torch.stack(metrics).mean(dim=0).tolist()
    return PPOUpdate(env_steps, policy_loss, value_loss, entropy, approx_kl)
