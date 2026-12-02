"""Schemas and CSV I/O for episode results and validation learning curves."""

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from whnav.env.rules import Outcome
from whnav.env.scenario import SPLITS
from whnav.eval.controller import METHODS as METHODS

METHOD_LABELS = dict(
    zip(
        METHODS,
        (
            "PPO (4 frames)",
            "Recurrent PPO",
            "Recurrent PPO + occupancy prediction",
            "Motion-predicting planner",
            "Last-seen A*",
            "Privileged A*",
            "Freeze heuristic",
        ),
        strict=True,
    )
)


@dataclass(frozen=True)
class EpisodeResult:
    """One completed evaluation episode.

    ``train_seed`` is -1 for deterministic controllers, which have no
    checkpoint. ``episode_return`` is exported as the CSV column ``return``.
    """

    method: str
    train_seed: int
    checkpoint: str | None
    scenario_id: str
    split: str
    base_id: int
    layout_id: int
    pattern: str
    d: int
    p: float
    f: float
    f_realized: float
    outcome: str
    steps: int
    episode_return: float
    horizon: int
    shortest_path: int
    wall_clock_s: float


@dataclass(frozen=True)
class LearningCurveRow:
    """Validation metrics at a single training step for one method and seed."""

    method: str
    train_seed: int
    env_steps: int
    success_rate: float
    collision_rate: float
    deadline_rate: float
    mean_return: float
    n_episodes: int
    wall_clock_s: float


def _episode_csv_row(row: EpisodeResult) -> dict[str, object]:
    """Check the episode outcome and return before producing its CSV row."""
    # Use the closed form in SPEC §2.5 independently of the simulator's reward code.
    terminal_rewards = {
        Outcome.SUCCESS.value: 1.0,
        Outcome.COLLISION.value: -1.0,
        Outcome.DEADLINE.value: 0.0,
    }
    if row.outcome not in terminal_rewards:
        raise ValueError(f"{row.scenario_id}: invalid outcome {row.outcome!r}")
    if not 1 <= row.steps <= row.horizon:
        raise ValueError(f"{row.scenario_id}: steps must lie within the episode horizon")
    if row.outcome == Outcome.DEADLINE.value and row.steps != row.horizon:
        raise ValueError(f"{row.scenario_id}: a deadline outcome must reach the horizon")
    expected = terminal_rewards[row.outcome] - 0.5 * row.steps / row.horizon
    if not isclose(row.episode_return, expected, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{row.scenario_id}: return {row.episode_return} should be {expected}")
    return {
        "return" if key == "episode_return" else key: value for key, value in asdict(row).items()
    }


def episode_results_path(
    split: str, method: str, train_seed: int = -1, *, root: str | Path = "results"
) -> Path:
    """Return the CSV path for one combination of split, method and training seed."""
    if split not in SPLITS:
        raise ValueError(f"unknown scenario split {split!r}")
    if method not in METHODS:
        raise ValueError(f"unknown evaluation method {method!r}")
    return Path(root) / split / f"{method}_seed{train_seed}.csv"


def write_rows(rows: Iterable[EpisodeResult | LearningCurveRow], path: str | Path) -> None:
    """Replace a CSV after validating any episode rows.

    Use :func:`episode_results_path` for the standard episode CSV layout.
    """
    path = Path(path)
    data = []
    row_type = None
    for row in rows:
        if not isinstance(row, (EpisodeResult, LearningCurveRow)):
            raise TypeError("expected EpisodeResult or LearningCurveRow")
        if row_type is not None and type(row) is not row_type:
            raise ValueError("a CSV must contain a single row type")
        row_type = type(row)
        data.append(_episode_csv_row(row) if isinstance(row, EpisodeResult) else asdict(row))
    if not data:
        raise ValueError("at least one result row is required")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_rows(path: str | Path) -> pd.DataFrame:
    """Load result CSV data, preserving scenario IDs and numeric precision."""
    strings = ("method", "checkpoint", "scenario_id", "split", "pattern", "outcome")
    floats = (
        "p",
        "f",
        "f_realized",
        "return",
        "wall_clock_s",
        "success_rate",
        "collision_rate",
        "deadline_rate",
        "mean_return",
    )
    return pd.read_csv(
        path,
        dtype=dict.fromkeys(strings, "string"),
        converters=dict.fromkeys(floats, float),
        keep_default_na=False,
        na_values={"checkpoint": [""]},
    )
