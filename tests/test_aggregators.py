"""Tests for the robust aggregation baselines."""

import numpy as np
import pytest

from src.ml.aggregators import mean, trimmed_mean
from src.ml.secure_fl_driver import ScenarioConfig


def test_trimmed_mean_of_three_is_coordinate_median():
    rng = np.random.default_rng(0)
    ups = [rng.standard_normal(1000).astype(np.float32) for _ in range(3)]
    np.testing.assert_allclose(trimmed_mean(ups, 0.2), np.median(np.stack(ups), axis=0), atol=1e-7)


def test_trimmed_mean_ignores_one_huge_outlier_per_coordinate():
    honest = [np.full(10, 0.1), np.full(10, 0.2)]
    attacker = np.full(10, 1000.0)
    assert np.allclose(trimmed_mean(honest + [attacker]), 0.2)
    assert mean(honest + [attacker])[0] > 300


def test_trimmed_mean_general_n():
    ups = [np.array([float(v)]) for v in (1, 2, 3, 4, 100)]
    # beta=0.2, n=5 -> k=1: drop 1 and 100 -> mean(2,3,4)=3
    assert trimmed_mean(ups, 0.2)[0] == pytest.approx(3.0)


def test_trimmed_mean_validation():
    with pytest.raises(ValueError):
        trimmed_mean([np.zeros(3)] * 3, beta=0.6)
    with pytest.raises(ValueError):
        trimmed_mean([np.zeros(3)] * 2, beta=0.2)


def test_robust_aggregator_rejected_under_secagg():
    with pytest.raises(ValueError):
        ScenarioConfig("x", secagg=True, aggregator="trimmed_mean")
