"""Evaluation controller for the frame-stack PPO policy."""

from typing import Any

import torch

from whnav.agents.frame_stack import FrameBuffer, Observation
from whnav.agents.networks import ActorCritic
from whnav.eval.controller import Controller, StaticInfo


class PolicyController(Controller):
    """Sample actions from a trained PPO policy using a fixed observation history."""

    name = "ppo4"
    privileged = False

    def __init__(self, agent: ActorCritic, k: int = 4) -> None:
        self._agent = agent
        self._history = FrameBuffer(k)
        self._device = next(agent.parameters()).device
        self._action_rng = torch.Generator(device=self._device)
        self._unseeded_episodes = 0

    def reset(self, static: StaticInfo) -> None:
        """Clear policy history and start the episode's independent action stream."""
        self._history.clear()
        seed = static.episode_seed
        if seed is None:
            seed = self._unseeded_episodes
            self._unseeded_episodes += 1
        self._action_rng.manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs: Observation, info: dict[str, Any] | None = None) -> int:
        """Sample one action using only the stacked observation."""
        stacked = self._history.push(obs)
        batch = {
            key: torch.as_tensor(array, device=self._device).unsqueeze(0)
            for key, array in stacked.items()
        }
        action, _, _, _ = self._agent.get_action_and_value(**batch, generator=self._action_rng)
        return int(action.item())
