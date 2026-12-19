"""Evaluation controller for learned warehouse policies."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from whnav.agents.aux_target import AUX_SIZE
from whnav.agents.frame_stack import FrameBuffer, Observation
from whnav.agents.networks import ActorCritic
from whnav.agents.recurrent_ppo import LSTMState, RecurrentAgent
from whnav.eval.controller import Controller, StaticInfo
from whnav.planners.references import robot_cell


class PolicyController(Controller):
    """Sample actions while preserving the policy's memory within an episode."""

    privileged = False
    _last_logits: np.ndarray

    def __init__(
        self, agent: ActorCritic | RecurrentAgent, k: int = 4, *, method: str = "ppo4"
    ) -> None:
        if isinstance(agent, RecurrentAgent):
            expected = "rppo_aux" if agent.aux_head is not None else "rppo"
        else:
            expected = "ppo4"
        if method != expected:
            raise ValueError(f"{type(agent).__name__} is incompatible with {method!r}")
        self.name = method
        self._agent = agent
        self._history = FrameBuffer(k) if method == "ppo4" else None
        self._state: LSTMState | None = None
        self._last_scores: np.ndarray | None = None
        self._device = next(agent.parameters()).device
        self._action_rng = torch.Generator(device=self._device)
        self._unseeded_episodes = 0

    def reset(self, static: StaticInfo) -> None:
        """Clear policy history and start the episode's independent action stream."""
        if self._history is not None:
            self._history.clear()
        if isinstance(self._agent, RecurrentAgent):
            self._state = self._agent.initial_state(1)
        self._last_scores = None
        seed = static.episode_seed
        if seed is None:
            seed = self._unseeded_episodes
            self._unseeded_episodes += 1
        self._action_rng.manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs: Observation, info: dict[str, Any] | None = None) -> int:
        """Sample one action from the observation and this episode's memory."""
        if isinstance(self._agent, RecurrentAgent) and self._agent.aux_head is not None:
            features = self._observe(self._agent, obs)
            action, _, _, _ = self._agent.score_actions(features, generator=self._action_rng)
            return int(action.item())
        observation = self._history.push(obs) if self._history is not None else obs
        batch = self._batch(observation)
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

    def _batch(self, obs: Observation) -> dict[str, Tensor]:
        return {
            key: torch.as_tensor(array, device=self._device).unsqueeze(0)
            for key, array in obs.items()
        }

    def _observe(self, agent: RecurrentAgent, obs: Observation) -> Tensor:
        """Advance one auxiliary-policy step and retain its local scores."""
        if self._state is None:
            raise RuntimeError("reset the auxiliary policy before observing")
        features, self._state = agent.get_states(
            **self._batch(obs), lstm_state=self._state, done=torch.zeros(1, device=self._device)
        )
        logits = agent.occupancy_logits(features)[0]
        self._last_logits = logits.cpu().numpy()
        scores = logits.sigmoid().cpu().numpy()
        row, col = robot_cell(obs)
        height, width = obs["grid"].shape[-2:]
        offsets = np.arange(AUX_SIZE) - AUX_SIZE // 2
        rows = row + offsets
        cols = col + offsets
        valid_rows = (0 <= rows) & (rows < height)
        valid_cols = (0 <= cols) & (cols < width)
        scores[~(valid_rows[:, None] & valid_cols[None, :])] = np.nan
        self._last_scores = scores
        return features

    @torch.inference_mode()
    def observe(self, obs: Observation) -> None:
        """Advance the auxiliary predictor without choosing an action."""
        if not isinstance(self._agent, RecurrentAgent) or self._agent.aux_head is None:
            raise RuntimeError("observe requires a method 3 policy")
        self._observe(self._agent, obs)

    def last_occupancy_scores(self) -> np.ndarray:
        """Return the latest robot-centered scores with NaN outside the map."""
        if self._last_scores is None:
            raise RuntimeError("observe a frame before requesting occupancy scores")
        return self._last_scores.copy()

    def last_occupancy_logits(self) -> np.ndarray:
        """Return raw logits from the same forward pass that produced the last scores."""
        if self._last_scores is None:
            raise RuntimeError("observe a frame before requesting occupancy logits")
        return self._last_logits.copy()
