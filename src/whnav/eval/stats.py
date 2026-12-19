"""Seeded percentile bootstrap comparisons for navigation results (SPEC §6.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from whnav.eval.metrics import per_run_means

_PAIRED_METHODS = frozenset(("rppo", "rppo_aux"))
_RATE_COLUMNS = ("success_rate", "collision_rate", "deadline_rate")
_MAX_BOOTSTRAP_BATCH_VALUES = 1_000_000


@dataclass(frozen=True)
class MethodComparison:
    """Estimate and percentile interval for method minus reference, with run values."""

    mean_difference: float
    ci: tuple[float, float]
    method_by_seed: dict[int, float]
    reference_by_seed: dict[int, float]
    differences_by_seed: dict[int, float] | None


def bootstrap_ci(
    x: Sequence[float] | np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Return a two-sided percentile interval for a statistic of a 1-D sample."""
    _validate_bootstrap(n_boot, alpha)
    values = np.asarray(x, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("bootstrap requires a nonempty one-dimensional sample of finite values")
    generator = np.random.default_rng(0) if rng is None else rng
    draws = np.empty(n_boot)
    batch_size = max(1, _MAX_BOOTSTRAP_BATCH_VALUES // values.size)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        samples = values[generator.integers(values.size, size=(stop - start, values.size))]
        if stat is np.mean:
            draws[start:stop] = samples.mean(axis=1)
        else:
            draws[start:stop] = np.fromiter(
                (stat(sample) for sample in samples), float, stop - start
            )
    return _percentile_interval(draws, alpha)


def compare_methods(
    df: pd.DataFrame,
    method: str,
    reference: str,
    *,
    metric: str = "success_rate",
    resample_bases: bool = False,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> MethodComparison:
    """Compare outcome rates from episode rows on one shared scenario set.

    The recurrent pair shares seed draws. Other learned methods resample
    independently, and deterministic controllers have one fixed run with
    seed -1. With ``resample_bases=True``, each replicate also shares a draw
    of bases across all runs, retaining every scenario from each sampled base.
    """
    _validate_bootstrap(n_boot, alpha)
    if metric not in _RATE_COLUMNS:
        raise ValueError(f"metric must be one of {_RATE_COLUMNS}")
    if method == reference:
        raise ValueError("choose two distinct methods for comparison")

    episodes = df.loc[df["method"].isin((method, reference))]
    if set(episodes["method"]) != {method, reference}:
        raise ValueError("episode results are required for both methods")
    keys = ["method", "train_seed", "scenario_id"]
    if episodes[keys].isna().any().any() or episodes.duplicated(keys).any():
        raise ValueError("each method, seed and scenario must identify exactly one episode")
    if "split" in episodes and episodes["split"].nunique(dropna=False) != 1:
        raise ValueError("compare episodes from a single scenario split")

    rates = per_run_means(episodes, by=keys)
    table = rates.pivot(index=["method", "train_seed"], columns="scenario_id", values=metric)
    if table.isna().any().any():
        raise ValueError("all compared runs must contain the same scenarios")
    left = table.loc[method].sort_index()
    right = table.loc[reference].sort_index()
    left_fixed = -1 in left.index
    right_fixed = -1 in right.index
    if (left_fixed and len(left) != 1) or (right_fixed and len(right) != 1):
        raise ValueError("a method with deterministic seed -1 must have exactly one run")
    paired = {method, reference} == _PAIRED_METHODS
    if paired and (left_fixed or right_fixed or not left.index.equals(right.index)):
        raise ValueError("recurrent PPO and its auxiliary variant require matching training seeds")

    generator = np.random.default_rng(0) if rng is None else rng
    left_draw = generator.integers(len(left), size=(n_boot, len(left)))
    right_draw = left_draw if paired else generator.integers(len(right), size=(n_boot, len(right)))
    base_sample = (
        _sample_bases(episodes, table.columns, n_boot, generator) if resample_bases else None
    )
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    left_boot = _resampled_run_values(left_values, left_draw, base_sample)
    right_boot = _resampled_run_values(right_values, right_draw, base_sample)
    left_means = left_values.mean(axis=1)
    right_means = right_values.mean(axis=1)
    differences = None
    if paired or left_fixed or right_fixed:
        seeds = right.index if left_fixed else left.index
        per_seed = left_means - right_means
        differences = dict(zip(seeds, per_seed.tolist(), strict=True))
        estimate = float(per_seed.mean())
        boot = (left_boot - right_boot).mean(axis=1)
    else:
        estimate = float(left_means.mean() - right_means.mean())
        boot = left_boot.mean(axis=1) - right_boot.mean(axis=1)

    return MethodComparison(
        mean_difference=estimate,
        ci=_percentile_interval(boot, alpha),
        method_by_seed=dict(zip(left.index, left_means.tolist(), strict=True)),
        reference_by_seed=dict(zip(right.index, right_means.tolist(), strict=True)),
        differences_by_seed=differences,
    )


def _validate_bootstrap(n_boot: int, alpha: float) -> None:
    """Check the replicate count and the tail probability."""
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("bootstrap requires n_boot >= 1 and 0 < alpha < 1")


def _percentile_interval(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute interval endpoints from the replicate statistics."""
    if not np.isfinite(draws).all():
        raise ValueError("bootstrap statistic must be finite on every resample")
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _sample_bases(
    episodes: pd.DataFrame, scenario_ids: pd.Index, n_boot: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw bases once per replicate and convert multiplicities to scenario weights."""
    bases = episodes[["scenario_id", "base_id"]].drop_duplicates().set_index("scenario_id")
    if bases.index.has_duplicates or bases["base_id"].isna().any():
        raise ValueError("every scenario must identify a single base shared by all runs")
    codes, labels = pd.factorize(bases.loc[scenario_ids, "base_id"])
    counts = np.zeros((n_boot, len(labels)), dtype=np.intp)
    draws = rng.integers(len(labels), size=counts.shape)
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
    scenarios_per_base = np.bincount(codes)
    return codes, counts / (counts @ scenarios_per_base)[:, None]


def _resampled_run_values(
    values: np.ndarray, run_draws: np.ndarray, base_sample: tuple[np.ndarray, np.ndarray] | None
) -> np.ndarray:
    """Evaluate the sampled runs using the fixed or resampled scenario set."""
    if base_sample is None:
        run_values = values.mean(axis=1)[None, :]
    else:
        codes, weights = base_sample
        sums_by_base = np.array([np.bincount(codes, weights=row) for row in values])
        run_values = weights @ sums_by_base.T
    return np.take_along_axis(run_values, run_draws, axis=1)
