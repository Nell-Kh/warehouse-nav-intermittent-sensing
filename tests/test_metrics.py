"""Navigation metrics on episode tables with known answers (EVAL-3)."""

import math

import pandas as pd
import pytest

from whnav.eval.metrics import outcome_rates, per_run_means, steps_to_goal


def test_outcome_rates_and_success_only_goal_steps() -> None:
    episodes = pd.DataFrame(
        {"outcome": ["success", "collision", "deadline", "success"], "steps": [7, 1, 60, 11]}
    )

    assert outcome_rates(episodes) == {
        "success_rate": 0.5,
        "collision_rate": 0.25,
        "deadline_rate": 0.25,
    }
    assert steps_to_goal(episodes) == {"success_rate": 0.5, "steps_to_goal": 9.0}


def test_absent_outcomes_and_undefined_goal_steps() -> None:
    episodes = pd.DataFrame({"outcome": ["deadline"], "steps": [60]})

    assert outcome_rates(episodes) == {
        "success_rate": 0.0,
        "collision_rate": 0.0,
        "deadline_rate": 1.0,
    }
    goal = steps_to_goal(episodes)
    assert goal["success_rate"] == 0.0
    assert math.isnan(goal["steps_to_goal"])


def test_per_run_means_keep_methods_seeds_and_conditions_separate() -> None:
    episodes = pd.DataFrame(
        [
            ("ppo4", 1, "none", 0, 0.5, "success", 8),
            ("ppo4", 1, "none", 0, 0.5, "collision", 1),
            ("ppo4", 1, "none", 0, 0.7, "success", 12),
            ("ppo4", 1, "scattered", 1, 0.5, "deadline", 20),
            ("ppo4", 2, "none", 0, 0.5, "success", 5),
            ("ppo4", 2, "none", 0, 0.5, "success", 7),
            ("freeze", -1, "none", 0, 0.5, "success", 10),
        ],
        columns=["method", "train_seed", "pattern", "d", "p", "outcome", "steps"],
    )
    expected = pd.DataFrame(
        [
            ("freeze", -1, "none", 0, 0.5, 1.0, 0.0, 0.0, 10.0, 1),
            ("ppo4", 1, "none", 0, 0.5, 0.5, 0.5, 0.0, 8.0, 2),
            ("ppo4", 1, "none", 0, 0.7, 1.0, 0.0, 0.0, 12.0, 1),
            ("ppo4", 1, "scattered", 1, 0.5, 0.0, 0.0, 1.0, math.nan, 1),
            ("ppo4", 2, "none", 0, 0.5, 1.0, 0.0, 0.0, 6.0, 2),
        ],
        columns=[
            "method",
            "train_seed",
            "pattern",
            "d",
            "p",
            "success_rate",
            "collision_rate",
            "deadline_rate",
            "steps_to_goal",
            "n_episodes",
        ],
    )
    pd.testing.assert_frame_equal(per_run_means(episodes), expected)

    whole_runs = per_run_means(episodes, by=("method", "train_seed"))
    first_seed = whole_runs.set_index(["method", "train_seed"]).loc[("ppo4", 1)]
    assert first_seed.to_dict() == {
        "success_rate": 0.5,
        "collision_rate": 0.25,
        "deadline_rate": 0.25,
        "steps_to_goal": 10.0,
        "n_episodes": 4,
    }


@pytest.mark.parametrize("outcome", ["running", None, "unknown"])
def test_rejects_outcomes_outside_the_terminal_partition(outcome: str | None) -> None:
    episodes = pd.DataFrame({"outcome": ["success", outcome], "steps": [3, 6]})

    with pytest.raises(ValueError, match="outcome must be"):
        outcome_rates(episodes)


def test_rejects_missing_episodes_or_successful_step_counts() -> None:
    with pytest.raises(ValueError, match="at least one episode"):
        outcome_rates(pd.DataFrame(columns=["outcome", "steps"]))
    with pytest.raises(ValueError, match="finite, positive step count"):
        steps_to_goal(pd.DataFrame({"outcome": ["success"], "steps": [None]}))
