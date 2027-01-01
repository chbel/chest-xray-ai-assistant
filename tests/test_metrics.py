import numpy as np

from cxr.metrics import (
    binary_metrics,
    bootstrap_ci,
    energy_inside,
    expected_calibration_error,
    reliability_curve,
    youden_threshold,
)


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = youden_threshold(y, p)
    m = binary_metrics(y, p, thr)
    assert m["auc"] == 1.0 and m["accuracy"] == 1.0
    assert m["sensitivity"] == 1.0 and m["specificity"] == 1.0


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 300), 0, 1)
    point = binary_metrics(y, p, 0.5)
    ci = bootstrap_ci(y, p, 0.5, n_boot=200, seed=0)
    lo, hi = ci["auc"]
    assert lo <= point["auc"] <= hi


def test_ece_zero_when_calibrated_and_high_when_not():
    y = np.array([1] * 80 + [0] * 20)
    calibrated = np.full(100, 0.8)
    overconfident = np.full(100, 0.99)
    assert expected_calibration_error(y, calibrated) < 1e-9
    assert expected_calibration_error(y, overconfident) > 0.15


def test_reliability_curve_shapes():
    conf, freq = reliability_curve([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.3], n_bins=5)
    assert conf.shape == freq.shape and len(conf) > 0


def test_energy_inside_mask():
    heat = np.array([[1.0, 3.0], [0.0, 0.0]])
    assert energy_inside(heat, np.array([[0, 1], [0, 0]])) == 0.75
