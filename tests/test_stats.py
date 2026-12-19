"""Bootstrap acceptance tests for the EVAL-4 comparison protocol."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from whnav.eval.stats import bootstrap_ci, compare_methods


def _episodes(
    runs: dict[str, dict[int, Sequence[str]]], base_ids: Sequence[int] = (10, 20)
) -> pd.DataFrame:
    """Build episode data with shared scenario IDs across methods and runs."""
    rows = [
        (method, seed, f"sc-{index}", base, "val", outcome, 4)
        for method, seeds in runs.items()
        for seed, outcomes in seeds.items()
        for index, (base, outcome) in enumerate(zip(base_ids, outcomes, strict=True))
    ]
    return pd.DataFrame(
        rows,
        columns=["method", "train_seed", "scenario_id", "base_id", "split", "outcome", "steps"],
    )


def test_large_normal_sample_interval_contains_the_true_mean() -> None:
    mean = 2.5
    values = np.random.default_rng(421).normal(mean, 1, size=2500)
    low, high = bootstrap_ci(values, n_boot=2500, rng=np.random.default_rng(991))

    assert low < mean < high
    assert high - low < 0.1


def test_custom_statistic_and_seed_are_reproducible() -> None:
    values = np.array([1.0, 2.0, 3.0, 8.0, 10.0])
    draws = np.random.default_rng(62).integers(5, size=(200, 5))
    expected = np.quantile(np.median(values[draws], axis=1), [0.1, 0.9])
    result = bootstrap_ci(values, np.median, n_boot=200, alpha=0.2, rng=np.random.default_rng(62))

    assert result == pytest.approx(expected)
    assert result == bootstrap_ci(
        values, np.median, n_boot=200, alpha=0.2, rng=np.random.default_rng(62)
    )


def test_recurrent_comparison_pairs_seed_labels_and_reports_signed_differences() -> None:
    episodes = _episodes(
        {
            "rppo": {2: ["collision", "collision"], 1: ["success", "collision"]},
            "rppo_aux": {1: ["success", "success"], 2: ["deadline", "collision"]},
        }
    ).sample(frac=1, random_state=591)
    result = compare_methods(episodes, "rppo_aux", "rppo", n_boot=1000)

    assert result.method_by_seed == {1: 1.0, 2: 0.0}
    assert result.reference_by_seed == {1: 0.5, 2: 0.0}
    assert result.differences_by_seed == {1: 0.5, 2: 0.0}
    assert result.mean_difference == 0.25
    assert result.ci == (0.0, 0.5)


def test_identical_recurrent_runs_have_a_zero_interval_even_with_base_resampling() -> None:
    seeds = {1: ["success", "collision", "deadline"], 2: ["success", "success", "success"]}
    episodes = _episodes({"rppo": seeds, "rppo_aux": seeds}, base_ids=(10, 10, 20))

    for resample in (False, True):
        result = compare_methods(episodes, "rppo_aux", "rppo", resample_bases=resample, n_boot=500)
        assert result.mean_difference == 0.0
        assert result.ci == (0.0, 0.0)
        assert result.differences_by_seed == {1: 0.0, 2: 0.0}


def test_other_learned_methods_resample_runs_independently() -> None:
    seeds = {1: ["success", "success"], 2: ["collision", "collision"]}
    episodes = _episodes({"rppo": seeds, "ppo4": seeds})
    result = compare_methods(episodes, "rppo", "ppo4", n_boot=1000, rng=np.random.default_rng(62))

    assert result.mean_difference == 0.0
    assert result.method_by_seed == result.reference_by_seed == {1: 1.0, 2: 0.0}
    assert result.differences_by_seed is None
    assert result.ci == (-1.0, 1.0)


def test_reference_comparison_uses_one_deterministic_run() -> None:
    episodes = _episodes(
        {
            "ppo4": {1: ["success", "success"], 2: ["success", "collision"]},
            "planner": {-1: ["collision", "collision"]},
        }
    )
    result = compare_methods(episodes, "ppo4", "planner", metric="collision_rate", n_boot=1000)
    reverse = compare_methods(episodes, "planner", "ppo4", metric="collision_rate", n_boot=1000)

    assert result.method_by_seed == {1: 0.0, 2: 0.5}
    assert result.reference_by_seed == {-1: 1.0}
    assert result.differences_by_seed == {1: -1.0, 2: -0.5}
    assert result.mean_difference == -0.75
    assert result.ci == (-1.0, -0.5)
    assert reverse.differences_by_seed == {1: 1.0, 2: 0.5}
    assert reverse.mean_difference == 0.75
    assert reverse.ci == (0.5, 1.0)


def test_two_level_bootstrap_resamples_runs_and_whole_shared_bases() -> None:
    method = [[1, 1, 0], [0, 0, 1]]
    reference = [[0, 1, 1], [1, 1, 1]]
    matches = {0: "collision", 1: "success"}
    episodes = _episodes(
        {
            "ppo4": {seed: [matches[x] for x in row] for seed, row in enumerate(method, 1)},
            "rppo": {seed: [matches[x] for x in row] for seed, row in enumerate(reference, 1)},
        },
        base_ids=(10, 10, 20),
    ).sample(frac=1, random_state=91)
    rng = np.random.default_rng(35)
    draws = [rng.integers(2, size=(400, 2)) for _ in range(3)]
    by_base = ([0, 1], [2])
    differences = []
    for left_seeds, right_seeds, bases in zip(*draws, strict=True):
        scenarios = [scenario for base in bases for scenario in by_base[base]]
        left = [method[seed][scenario] for seed in left_seeds for scenario in scenarios]
        right = [reference[seed][scenario] for seed in right_seeds for scenario in scenarios]
        differences.append(np.mean(left) - np.mean(right))

    result = compare_methods(
        episodes, "ppo4", "rppo", resample_bases=True, n_boot=400, rng=np.random.default_rng(35)
    )
    assert result.ci == pytest.approx(np.quantile(differences, [0.025, 0.975]))
    assert result.mean_difference == pytest.approx(-1 / 3)
    assert result == compare_methods(
        episodes, "ppo4", "rppo", resample_bases=True, n_boot=400, rng=np.random.default_rng(35)
    )


@pytest.mark.parametrize("values", [[], [1.0, np.nan], [[1.0]]])
def test_bootstrap_rejects_invalid_samples(values: Sequence[float]) -> None:
    with pytest.raises(ValueError, match="one-dimensional sample of finite values"):
        bootstrap_ci(values)


def test_comparison_rejects_incomplete_scenario_sets_and_unmatched_seeds() -> None:
    seeds = {1: ["success", "collision"], 2: ["collision", "success"]}
    episodes = _episodes({"rppo": seeds, "rppo_aux": seeds})

    with pytest.raises(ValueError, match="contain the same scenarios"):
        compare_methods(episodes.iloc[1:], "rppo_aux", "rppo")
    with pytest.raises(ValueError, match="matching training seeds"):
        compare_methods(episodes.iloc[2:], "rppo_aux", "rppo")


def test_comparison_rejects_duplicate_episodes_and_inconsistent_base_ids() -> None:
    episodes = _episodes(
        {"ppo4": {1: ["success", "collision"]}, "freeze": {-1: ["collision", "success"]}}
    )
    with pytest.raises(ValueError, match="identify exactly one episode"):
        compare_methods(pd.concat([episodes, episodes.iloc[:1]]), "ppo4", "freeze")

    episodes.loc[0, "base_id"] = 30
    with pytest.raises(ValueError, match="single base shared by all runs"):
        compare_methods(episodes, "ppo4", "freeze", resample_bases=True)
