"""Train and reload the actual periodic validation checkpoints."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch

from whnav.agents.checkpoints import load_controller
from whnav.agents.config import PPOConfig, RecurrentPPOConfig
from whnav.agents.policy_controller import PolicyController
from whnav.agents.ppo import make_demo_scenarios, train
from whnav.agents.recurrent_ppo import train as train_recurrent
from whnav.agents.validation import ValidationRecorder, ValidationSettings, curve_row
from whnav.eval.results import read_rows
from whnav.eval.runner import evaluate


@pytest.mark.parametrize("method", ["ppo4", "rppo", "rppo_aux"])
def test_reload_reproduces_logged_validation(method: str, tmp_path: Path) -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    training = make_demo_scenarios()
    validation = [replace(scenario, split="val") for scenario in training[:4]]
    settings = ValidationSettings(interval=32, n_bases=4, n_jobs=1, torch_threads=1)
    counts = dict(total_timesteps=64, num_envs=2, num_steps=16, num_minibatches=2)
    if method == "ppo4":
        config = PPOConfig(**counts, frame_stack=4)
    else:
        config = RecurrentPPOConfig(**counts, method=method, lam=0.5 if method == "rppo_aux" else 0)
    recorder = ValidationRecorder(
        config,
        method,
        validation,
        settings,
        results_dir=tmp_path,
        checkpoints_dir=tmp_path,
    )
    try:
        if method == "ppo4":
            result = train(config, training, on_update=recorder)
        else:
            result = train_recurrent(config, training, on_update=recorder)
        records = read_rows(recorder.curve)
        assert records.env_steps.tolist() == [32, 64]
        assert (recorder.checkpoints / "step32.pt").is_file()

        checkpoint = recorder.checkpoints / "step64.pt"
        reloaded = evaluate(
            partial(load_controller, checkpoint),
            validation,
            method=method,
            train_seed=config.seed,
        )
        original = evaluate(
            partial(PolicyController, result.agent, method=method, k=config.frame_stack),
            validation,
            method=method,
            train_seed=config.seed,
        )
        expected = curve_row(original, method=method, seed=config.seed, step=64, elapsed=0)
        actual = curve_row(reloaded, method=method, seed=config.seed, step=64, elapsed=0)
        assert actual == expected
        metrics = ("success_rate", "collision_rate", "deadline_rate", "mean_return", "n_episodes")
        for metric in metrics:
            assert records.iloc[-1][metric] == getattr(actual, metric)
    finally:
        torch.set_num_threads(previous_threads)
