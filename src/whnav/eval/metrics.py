"""Navigation metrics on episode results (SPEC §6.1 and §6.3)."""

from collections.abc import Sequence
from math import isclose

import numpy as np
import pandas as pd

from whnav.env.rules import Outcome

_OUTCOMES = (Outcome.SUCCESS, Outcome.COLLISION, Outcome.DEADLINE)
_RUN_COLUMNS = ("method", "train_seed", "pattern", "d", "p")


def outcome_rates(df: pd.DataFrame) -> dict[str, float]:
    """Return the success, collision and deadline rates over all episodes."""
    rates = _outcome_indicators(df).mean().to_dict()
    assert isclose(sum(rates.values()), 1.0)
    return rates


def steps_to_goal(df: pd.DataFrame) -> dict[str, float]:
    """Report mean steps on successes alongside the overall success rate.

    When every episode fails, mean steps to goal is NaN.
    """
    success = _outcome_indicators(df)["success_rate"]
    return {
        "success_rate": float(success.mean()),
        "steps_to_goal": float(_successful_steps(df, success).mean()),
    }


def per_run_means(df: pd.DataFrame, by: Sequence[str] = _RUN_COLUMNS) -> pd.DataFrame:
    """Return outcome rates, success-only mean steps and episode count per run and condition.

    Pass ``by=("method", "train_seed")`` for whole-run summaries across conditions.
    """
    columns = list(by)
    indicators = _outcome_indicators(df)
    steps = _successful_steps(df, indicators["success_rate"])
    episodes = pd.concat([df[columns], indicators, steps.rename("steps_to_goal")], axis=1)
    grouped = episodes.groupby(columns, observed=True, dropna=False)
    summary = grouped.mean()
    summary["n_episodes"] = grouped.size()
    return summary.reset_index()


def _outcome_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the three mutually exclusive terminal outcomes as columns."""
    if df.empty:
        raise ValueError("navigation metrics require at least one episode")
    outcomes = df["outcome"]
    if not outcomes.isin([outcome.value for outcome in _OUTCOMES]).all():
        raise ValueError("each episode outcome must be success, collision or deadline")
    return pd.DataFrame(
        {f"{outcome.value}_rate": outcomes.eq(outcome.value) for outcome in _OUTCOMES}
    )


def _successful_steps(df: pd.DataFrame, success: pd.Series) -> pd.Series:
    """Mask failed episodes so step means use a success-only denominator."""
    steps = pd.to_numeric(df["steps"].where(success)).astype(float)
    goal_steps = steps[success]
    if not np.isfinite(goal_steps).all() or (goal_steps < 1).any():
        raise ValueError("successful episodes must have a finite, positive step count")
    return steps
