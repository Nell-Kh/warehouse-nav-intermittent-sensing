"""Train and reload the actual periodic validation checkpoints."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from whnav.agents.aux_validation import masked_metrics
from whnav.agents.checkpoints import load_controller, occupancy_predictor_factory
from whnav.agents.config import PPOConfig, RecurrentPPOConfig
from whnav.agents.policy_controller import PolicyController
from whnav.agents.ppo import make_demo_scenarios, train
from whnav.agents.recurrent_ppo import train as train_recurrent
from whnav.agents.validation import ValidationRecorder, ValidationSettings, curve_row
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.prediction import Replay, auroc, score_predictor
from whnav.eval.results import read_rows
from whnav.eval.runner import evaluate, run_episode


@pytest.mark.parametrize("method", ["ppo4", "rppo", "rppo_aux"])
def test_reload_reproduces_logged_validation(method: str, tmp_path: Path) -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    training = make_demo_scenarios()
    validation = [replace(scenario, split="val") for scenario in training[:4]]
    settings = ValidationSettings(interval=32, n_bases=4, n_jobs=1, torch_threads=1)
    counts = dict(total_timesteps=64, num_envs=2, num_steps=16, num_minibatches=2, curriculum=True)
    if method == "ppo4":
        config = PPOConfig(**counts, frame_stack=4)
    else:
        config = RecurrentPPOConfig(
            **counts, method=method, lam=0.5 if method == "rppo_aux" else 0, pos_weight=3.5,
        )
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
        assert records.curriculum_stage.tolist() == ["full", "full"]
        assert records.curriculum_k.tolist() == [2, 2]
        if method == "rppo_aux":
            controller = load_controller(checkpoint)
            with WarehouseEnv(validation) as env:
                replays = [
                    Replay(scenario, run_episode(
                        env, controller, scenario, method=method, train_seed=config.seed,
                        record=True,
                    )[1])
                    for scenario in validation
                ]
            data = score_predictor(occupancy_predictor_factory(checkpoint), replays)
            expected_auc = auroc(data.scores, data.labels)
            expected_loss = -np.where(
                data.labels, config.pos_weight * np.log(data.scores), np.log1p(-data.scores),
            ).mean()
            assert records.iloc[-1].aux_auc == pytest.approx(expected_auc)
            assert records.iloc[-1].aux_loss == pytest.approx(expected_loss)
            assert records.aux_auc.between(0, 1).all()
            assert (records.aux_loss > 0).all()
        else:
            assert {"aux_auc", "aux_loss"}.isdisjoint(records.columns)
    finally:
        torch.set_num_threads(previous_threads)


def test_masked_metrics_with_no_positive_or_no_valid_cells():
    auc, loss = masked_metrics(np.zeros(2), np.zeros(2, dtype=bool), pos_weight=10)
    assert auc is None and loss == pytest.approx(np.log(2))
    assert masked_metrics(np.array([]), np.array([], dtype=bool), pos_weight=10) == (None, None)
