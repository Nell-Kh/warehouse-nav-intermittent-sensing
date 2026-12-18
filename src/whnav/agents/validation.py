"""Fixed validation subsets, learning curves and inference checkpoints."""

import csv
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from torch import nn

from whnav.agents.checkpoints import load_controller, save_checkpoint
from whnav.agents.config import PPOConfig, RecurrentPPOConfig
from whnav.agents.frame_stack import FrameStack
from whnav.agents.ppo import PPOUpdate
from whnav.env.scenario import Scenario
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.results import EpisodeResult, LearningCurveRow, write_rows
from whnav.eval.runner import evaluate


@dataclass(frozen=True)
class ValidationSettings:
    """Shared validation and CPU settings for learned runs."""

    interval: int
    n_bases: int
    n_jobs: int
    torch_threads: int

    def __post_init__(self) -> None:
        """Reject zero counts and noninteger settings."""
        for name in ("interval", "n_bases", "n_jobs", "torch_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


def load_validation_settings(path: str | Path) -> ValidationSettings:
    """Read the shared validation settings from JSON."""
    return ValidationSettings(**json.loads(Path(path).read_text(encoding="utf-8")))


def validation_subset(scenarios: Sequence[Scenario], n_bases: int) -> tuple[Scenario, ...]:
    """Select the same validation bases under every condition and rule adherence."""
    if not scenarios or any(scenario.split != "val" for scenario in scenarios):
        raise ValueError("expected a nonempty validation split")
    bases = set(sorted({scenario.base_id for scenario in scenarios})[:n_bases])
    return tuple(scenario for scenario in scenarios if scenario.base_id in bases)


def curve_row(
    episodes: Sequence[EpisodeResult], *, method: str, seed: int, step: int, elapsed: float
) -> LearningCurveRow:
    """Aggregate all three navigation outcomes and mean validation return."""
    outcomes = Counter(episode.outcome for episode in episodes)
    n = len(episodes)
    return LearningCurveRow(
        method=method,
        train_seed=seed,
        env_steps=step,
        success_rate=outcomes["success"] / n,
        collision_rate=outcomes["collision"] / n,
        deadline_rate=outcomes["deadline"] / n,
        mean_return=sum(episode.episode_return for episode in episodes) / n,
        n_episodes=n,
        wall_clock_s=elapsed,
    )


def _write_curve(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Atomically publish base curve fields and their optional diagnostics together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as stream:
        temp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class ValidationRecorder:
    """Evaluate a checkpoint at each configured rollout boundary and at the final update."""

    def __init__(
        self,
        config: PPOConfig,
        method: str,
        scenarios: Sequence[Scenario],
        settings: ValidationSettings,
        *,
        results_dir: Path = Path("results"),
        checkpoints_dir: Path = Path("checkpoints"),
    ) -> None:
        if settings.interval % config.batch_size:
            raise ValueError("validation interval must be a multiple of the rollout batch size")
        self.config = config
        self.method = method
        self.scenarios = validation_subset(scenarios, settings.n_bases)
        self.settings = settings
        self.curve = results_dir / "curves" / f"{method}_seed{config.seed}.csv"
        self.checkpoints = checkpoints_dir / method / f"seed{config.seed}"
        env = WarehouseEnv(self.scenarios)
        if method == "ppo4" and config.frame_stack > 1:
            env = FrameStack(env, config.frame_stack)
        with closing(env):
            self._space = env.observation_space
            self._num_actions = env.action_space.n
        self._rows: list[LearningCurveRow] = []
        self._extended_rows: list[dict[str, object]] = []
        self._start = perf_counter()

    def __call__(self, agent: nn.Module, update: PPOUpdate) -> None:
        """Record metrics for this update when its checkpoint is due."""
        step = update.env_steps
        if step % self.settings.interval and step != self.config.total_timesteps:
            return
        checkpoint = self.checkpoints / f"step{step}.pt"
        save_checkpoint(
            checkpoint,
            agent,
            method=self.method,
            config=self.config,
            env_steps=step,
            space=self._space,
            num_actions=self._num_actions,
        )
        extras: dict[str, object] = {}
        if self.config.curriculum:
            progress = update.curriculum
            extras.update(
                curriculum_stage=progress.stage if progress else None,
                curriculum_k=progress.k if progress else None,
            )
        if self.method == "rppo_aux":
            from whnav.agents.aux_validation import evaluate_auxiliary

            assert isinstance(self.config, RecurrentPPOConfig)
            episodes, auc, loss = evaluate_auxiliary(
                checkpoint, self.scenarios, seed=self.config.seed,
                threads=self.settings.torch_threads, n_jobs=self.settings.n_jobs,
                pos_weight=self.config.pos_weight,
            )
            extras.update(aux_auc=auc, aux_loss=loss)
        else:
            episodes = evaluate(
                partial(load_controller, checkpoint, threads=self.settings.torch_threads),
                self.scenarios,
                method=self.method,
                train_seed=self.config.seed,
                n_jobs=self.settings.n_jobs,
                checkpoint=checkpoint.name,
            )
        row = curve_row(
            episodes,
            method=self.method,
            seed=self.config.seed,
            step=step,
            elapsed=perf_counter() - self._start,
        )
        if extras:
            self._extended_rows.append(asdict(row) | extras)
            _write_curve(self.curve, self._extended_rows)
        else:
            self._rows.append(row)
            write_rows(self._rows, self.curve)
