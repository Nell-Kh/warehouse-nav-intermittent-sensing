"""Shared learned-method training entry points for tuning and final runs."""

import csv
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import TextIO

from torch import nn

from whnav.agents.config import (
    PPOConfig,
    RecurrentPPOConfig,
    load_ppo_config,
    load_recurrent_config,
)
from whnav.agents.curriculum import CurriculumProgress
from whnav.agents.ppo import PPOUpdate, TrainingResult, UpdateCallback, train
from whnav.agents.recurrent_ppo import train as train_recurrent
from whnav.env.scenario import Scenario

BASE_CONFIGS = {
    "ppo4": Path("configs/ppo4_nooutage.json"),
    "rppo": Path("configs/rppo.json"),
    "rppo_aux": Path("configs/rppo_aux.json"),
}
METHODS = tuple(BASE_CONFIGS)


def load_method_config(method: str, path: str | Path | None = None) -> PPOConfig:
    """Load settings for the selected architecture and validate their method."""
    config_path = path or BASE_CONFIGS[method]
    if method == "ppo4":
        config = load_ppo_config(config_path)
        if config.frame_stack != 4:
            raise ValueError("ppo4 requires four input frames")
        return config
    config = load_recurrent_config(config_path)
    if config.method != method:
        raise ValueError(f"requested {method!r}, but the configuration specifies {config.method!r}")
    return config


def fit(
    config: PPOConfig, scenarios: Sequence[Scenario], on_update: UpdateCallback | None = None
) -> TrainingResult[nn.Module]:
    """Train the appropriate PPO architecture on CPU."""
    if isinstance(config, RecurrentPPOConfig):
        return train_recurrent(config, scenarios, device="cpu", on_update=on_update)
    return train(config, scenarios, device="cpu", on_update=on_update)


class CurriculumLog:
    """Stream every curriculum update to a diagnostic CSV."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        names = ("env_steps", *(field.name for field in fields(CurriculumProgress)))
        self._writer = csv.DictWriter(stream, fieldnames=names)
        self._writer.writeheader()

    def __call__(self, agent: nn.Module, update: PPOUpdate) -> None:
        """Write the state at this rollout boundary if the curriculum is enabled."""
        if update.curriculum is not None:
            self._writer.writerow({"env_steps": update.env_steps, **asdict(update.curriculum)})
            self._stream.flush()
