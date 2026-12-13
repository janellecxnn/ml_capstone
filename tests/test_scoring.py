import numpy as np

from features.scoring import calibrate, logit


def test_no_calibration_returns_raw_scores():
    assert np.allclose(calibrate([0.1, 0.5, 0.9], None), [0.1, 0.5, 0.9])


def test_identity_platt_is_a_no_op():
    assert np.allclose(calibrate([0.01, 0.3, 0.99], {"method": "platt", "a": 1.0, "b": 0.0}), [0.01, 0.3, 0.99])


def test_calibration_keeps_the_ranking_and_stays_in_0_1():
    raw = np.linspace(0, 1, 101)
    out = calibrate(raw, {"method": "platt", "a": 0.8, "b": -2.0})
    assert np.all(np.diff(out) > 0)
    assert out.min() >= 0 and out.max() <= 1


def test_negative_intercept_lowers_inflated_scores():
    # Class weights inflate raw scores; a negative intercept pulls them down.
    assert calibrate([0.5], {"method": "platt", "a": 1.0, "b": -2.0})[0] < 0.5


def test_logit_is_finite_at_the_edges():
    assert np.all(np.isfinite(logit([0.0, 1.0])))
