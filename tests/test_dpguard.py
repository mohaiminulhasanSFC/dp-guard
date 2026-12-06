import math
import os
import tempfile

import numpy as np

from dpguard import (BudgetExceeded, PrivacyLedger, clip_l2, dp_aggregate, dp_count,
                     dp_histogram, dp_mean, dp_sum, gaussian_epsilon, noise_for_epsilon)


def test_clip_l2():
    assert math.isclose(np.linalg.norm(clip_l2([3.0, 4.0], 1.0)), 1.0)
    assert np.allclose(clip_l2([0.3, 0.4], 1.0), [0.3, 0.4])


def test_statistics_are_accurate_at_large_epsilon():
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 100, size=5000)
    assert abs(dp_mean(v, 0, 100, 1e6, rng) - v.mean()) < 0.01
    assert abs(dp_sum(v, 0, 100, 1e6, rng) - v.sum()) < 0.01
    assert abs(dp_count(v, 1e6, at_least=50, rng=rng) - np.sum(v >= 50)) < 0.01


def test_laplace_noise_has_the_right_scale():
    rng = np.random.default_rng(1)
    eps = 0.5
    draws = np.array([dp_count([1.0] * 10, eps, rng=rng) for _ in range(20000)]) - 10
    assert abs(draws.std() - math.sqrt(2) / eps) < 0.1  # Laplace std = sqrt(2) * scale


def test_values_are_clamped_before_release():
    assert dp_mean([1e9, 0, 0, 0], 0, 10, 1e6, np.random.default_rng(0)) < 10.0001


def test_histogram_bins():
    h = dp_histogram(["a", "a", "b"], 1e6, np.random.default_rng(0))
    assert round(h["a"]) == 2 and round(h["b"]) == 1


def test_dp_aggregate_clips_and_averages():
    updates = [np.array([10.0, 0.0]), np.array([0.0, 0.5])]
    mean, clipped = dp_aggregate(updates, clip_norm=1.0, noise_multiplier=0.0)
    assert clipped == 1
    assert np.allclose(mean, [0.5, 0.25])


def test_gaussian_accounting_roundtrip_and_monotonicity():
    sigma = noise_for_epsilon(2.0, steps=50, delta=1e-5)
    assert math.isclose(gaussian_epsilon(sigma, 50, 1e-5), 2.0, rel_tol=1e-9)
    assert gaussian_epsilon(2.0, 10, 1e-5) < gaussian_epsilon(1.0, 10, 1e-5)
    assert gaussian_epsilon(1.0, 10, 1e-5) < gaussian_epsilon(1.0, 20, 1e-5)


def test_ledger_refuses_overspend_and_persists():
    ledger = PrivacyLedger(epsilon=1.0)
    ledger.spend("q1", 0.6)
    try:
        ledger.spend("q2", 0.5)
        raise AssertionError("expected BudgetExceeded")
    except BudgetExceeded:
        pass
    ledger.spend("q2", 0.4)
    assert math.isclose(ledger.remaining_epsilon, 0.0, abs_tol=1e-9)
    path = os.path.join(tempfile.mkdtemp(), "ledger.json")
    ledger.save(path)
    again = PrivacyLedger.load(path)
    assert len(again.entries) == 2 and math.isclose(again.spent_epsilon, 1.0)
