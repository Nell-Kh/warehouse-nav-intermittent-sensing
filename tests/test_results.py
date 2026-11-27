from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest

from whnav.eval.results import EpisodeResult, LearningCurveRow, read_rows, write_rows


@pytest.fixture
def episode() -> EpisodeResult:
    """A small successful episode with a numeric-looking scenario ID."""
    return EpisodeResult(
        method="planner",
        train_seed=-1,
        checkpoint=None,
        scenario_id="001",
        split="test",
        base_id=0,
        layout_id=0,
        pattern="none",
        d=0,
        p=0.5,
        f=0.0,
        f_realized=0.0,
        outcome="success",
        steps=2,
        episode_return=0.75,
        horizon=4,
        shortest_path=2,
        wall_clock_s=0.012345678901234567,
    )


@pytest.mark.parametrize(
    ("outcome", "steps", "episode_return"),
    [("success", 2, 0.75), ("collision", 2, -1.25), ("deadline", 4, -0.5)],
)
def test_episode_csv_round_trip(
    tmp_path: Path, episode: EpisodeResult, outcome: str, steps: int, episode_return: float
) -> None:
    """Check each terminal return and preserve CSV column names and values."""
    episode = replace(episode, outcome=outcome, steps=steps, episode_return=episode_return)
    path = tmp_path / "test" / "planner_seed-1.csv"
    write_rows([episode], path)

    frame = read_rows(path)
    expected = asdict(episode)
    expected["return"] = expected.pop("episode_return")
    actual = frame.iloc[0].to_dict()
    assert pd.isna(actual.pop("checkpoint"))
    expected.pop("checkpoint")
    assert actual == expected


def test_learning_curve_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "curve.csv"
    row = LearningCurveRow("ppo4", 1, 100, 0.5, 0.125, 0.375, 0.25, 8, 1.125)
    write_rows([row], path)
    assert read_rows(path).iloc[0].to_dict() == asdict(row)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"episode_return": 0.7}, "return"),
        ({"steps": 5}, "horizon"),
        ({"outcome": "running"}, "outcome"),
    ],
)
def test_invalid_episode_leaves_existing_results_intact(
    tmp_path: Path, episode: EpisodeResult, overrides: dict[str, float | int | str], message: str
) -> None:
    """Reject a malformed episode without replacing an existing result file."""
    path = tmp_path / "episodes.csv"
    write_rows([episode], path)
    original = path.read_bytes()

    with pytest.raises(ValueError, match=message):
        write_rows([episode, replace(episode, **overrides)], path)

    assert path.read_bytes() == original
