"""Known-answer checks for threshold and normalized area calculations."""

import pytest

from whnav.agents.data_efficiency import curve_auc, paired_bootstrap, steps_to_threshold


def test_first_crossing_and_unreached_threshold() -> None:
    curve = [(10, 0.2), (20, 0.8), (30, 0.75), (40, 0.9)]
    assert steps_to_threshold(curve, 0.8) == 20
    assert steps_to_threshold(curve, 0.95) is None


def test_normalized_auc_weights_uneven_spacing() -> None:
    assert curve_auc([(10, 0.0), (20, 1.0), (40, 1.0)]) == pytest.approx(25 / 30)


def test_constant_paired_deltas_give_degenerate_interval() -> None:
    assert paired_bootstrap([0.25] * 5, seed=0, n_resamples=100) == (0.25, 0.25)
