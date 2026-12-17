"""Portable CPU inference checkpoints for learned warehouse policies."""

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import gymnasium as gym
import torch
from torch import nn

from whnav.agents.config import PPOConfig, RecurrentPPOConfig
from whnav.agents.networks import ActorCritic
from whnav.agents.policy_controller import PolicyController
from whnav.agents.recurrent_ppo import build_recurrent_agent
from whnav.eval.controller import OccupancyPredictor, StaticInfo

CHECKPOINT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    agent: nn.Module,
    *,
    method: str,
    config: PPOConfig,
    env_steps: int,
    space: gym.spaces.Dict,
    num_actions: int,
) -> None:
    """Atomically write model weights, observation shapes and training metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "method": method,
        "config": asdict(config),
        "env_steps": env_steps,
        "shapes": {key: [int(dimension) for dimension in box.shape] for key, box in space.items()},
        "num_actions": int(num_actions),
        "weights": {key: value.detach().cpu() for key, value in agent.state_dict().items()},
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_controller(path: str | Path, *, threads: int | None = None) -> PolicyController:
    """Reconstruct a policy on CPU from weights and the original network configuration."""
    if threads is not None:
        torch.set_num_threads(threads)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {payload['version']!r}")

    method = payload["method"]
    shapes = payload["shapes"]
    space = gym.spaces.Dict(
        {key: gym.spaces.Box(0.0, 1.0, tuple(shapes[key])) for key in ("grid", "scalars")}
    )
    with torch.random.fork_rng(devices=[]):
        if method == "ppo4":
            config = PPOConfig(**payload["config"])
            agent = ActorCritic(space, payload["num_actions"], hidden=config.hidden)
        elif method in ("rppo", "rppo_aux"):
            config = RecurrentPPOConfig(**payload["config"])
            agent = build_recurrent_agent(config, space, payload["num_actions"])
        else:
            raise ValueError(f"unknown learned method {method!r}")
    agent.load_state_dict(payload["weights"])
    agent.eval()
    return PolicyController(agent, k=config.frame_stack, method=method)


def _load_predictor(path: Path, static: StaticInfo) -> OccupancyPredictor:
    """Load and reset an independent auxiliary predictor for one replay."""
    controller = load_controller(path, threads=1)
    if controller.name != "rppo_aux":
        raise ValueError("prediction replays require a method 3 checkpoint")
    controller.reset(static)
    return controller


def occupancy_predictor_factory(path: str | Path) -> Callable[[StaticInfo], OccupancyPredictor]:
    """Bind a method 3 checkpoint for the prediction-quality replay registry."""
    return partial(_load_predictor, Path(path))
