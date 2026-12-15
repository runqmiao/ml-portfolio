"""Tests for quantitative metrics using hand-computed values."""
import numpy as np

from celt_resnn.eval.metrics import mse, rmse, r2_score, evaluate


def test_mse_and_rmse():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 4.0])
    assert np.isclose(mse(y, p), 1.0 / 3.0)
    assert np.isclose(rmse(y, p), np.sqrt(1.0 / 3.0))


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(mse(y, y), 0.0)
    assert np.isclose(r2_score(y, y), 1.0)


def test_r2_known_value():
    # R2 of always predicting the mean is 0.
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.full_like(y, y.mean())
    assert np.isclose(r2_score(y, p), 0.0)


def test_nan_handling():
    y = np.array([1.0, np.nan, 3.0])
    p = np.array([1.0, 99.0, 3.0])
    out = evaluate(y, p)
    assert out["n_points"] == 2
    assert np.isclose(out["mse"], 0.0)
