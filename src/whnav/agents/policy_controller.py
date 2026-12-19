"""Evaluation controller for learned warehouse policies."""

from typing import Any

import torch

from whnav.agents.frame_stack import FrameBuffer, Observation
from whnav.agents.networks import ActorCritic
from whnav.agents.recurrent_ppo import LSTMState, RecurrentAgent
from whnav.eval.controller import Controller, StaticInfo


class PolicyController(Controller):
    """Sample actions while preserving the policy's memory within an episode."""

    privileged = False

    def __init__(
        self, agent: ActorCritic | RecurrentAgent, k: int = 4, *, method: str = "ppo4"
    ) -> None:
        expected = "rppo" if isinstance(agent, RecurrentAgent) else "ppo4"
        if method != expected:
            raise ValueError(f"{type(agent).__name__} is incompatible with {method!r}")
        self.name = method
        self._agent = agent
        self._history = FrameBuffer(k) if method == "ppo4" else None
        self._state: LSTMState | None = None
        self._device = next(agent.parameters()).device
        self._action_rng = torch.Generator(device=self._device)
        self._unseeded_episodes = 0

    def reset(self, static: StaticInfo) -> None:
        """Clear policy history and start the episode's independent action stream."""
        if self._history is not None:
            self._history.clear()
        if isinstance(self._agent, RecurrentAgent):
            self._state = self._agent.initial_state(1)
        seed = static.episode_seed
        if seed is None:
            seed = self._unseeded_episodes
            self._unseeded_episodes += 1
        self._action_rng.manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs: Observation, info: dict[str, Any] | None = None) -> int:
        """Sample one action from the observation and this episode's memory."""
        observation = self._history.push(obs) if self._history is not None else obs
        batch = {
            key: torch.as_tensor(array, device=self._device).unsqueeze(0)
            for key, array in observation.items()
        }
        if isinstance(self._agent, RecurrentAgent):
            if self._state is None:
                raise RuntimeError("reset the recurrent policy before calling act")
            action, _, _, _, self._state = self._agent.get_action_and_value(
                **batch,
                lstm_state=self._state,
                done=torch.zeros(1, device=self._device),
                generator=self._action_rng,
            )
        else:
            action, _, _, _ = self._agent.get_action_and_value(**batch, generator=self._action_rng)
        return int(action.item())
