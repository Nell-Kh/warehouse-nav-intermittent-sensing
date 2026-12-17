"""Shared learned-method training entry points for tuning and final runs."""

from collections.abc import Sequence
from pathlib import Path

from torch import nn

from whnav.agents.config import (
    PPOConfig,
    RecurrentPPOConfig,
    load_ppo_config,
    load_recurrent_config,
)
from whnav.agents.ppo import TrainingResult, UpdateCallback, train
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
