"""Validation learning-curve metrics for the learned methods."""

from collections.abc import Sequence
from math import fsum

import numpy as np

Curve = Sequence[tuple[int, float]]


def steps_to_threshold(curve: Curve, threshold: float) -> int | None:
    """Return the first logged step reaching the threshold, if any."""
    return next((step for step, rate in curve if rate >= threshold), None)


def curve_auc(curve: Curve) -> float:
    """Return trapezoidal area divided by the observed range of environment steps."""
    if len(curve) < 2:
        raise ValueError("AUC requires at least two validation evaluations")
    intervals = []
    for (start, first), (end, second) in zip(curve, curve[1:], strict=False):
        if end <= start:
            raise ValueError("environment steps must be strictly increasing")
        intervals.append((end - start) * (first + second) * 0.5)
    return fsum(intervals) / (curve[-1][0] - curve[0][0])


def paired_bootstrap(
    deltas: Sequence[float], *, seed: int, n_resamples: int
) -> tuple[float, float]:
    """Return the 95% percentile interval over paired seed-level differences."""
    if len(deltas) < 2 or n_resamples < 1:
        raise ValueError("bootstrap requires at least two seed pairs and one draw")
    rng = np.random.default_rng(seed)
    means = rng.choice(deltas, size=(n_resamples, len(deltas)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)
