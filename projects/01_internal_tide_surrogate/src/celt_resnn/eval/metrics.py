"""Quantitative evaluation metrics for the residual correction."""
from __future__ import annotations

from typing import Dict

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error over finite values."""
    y_true, y_pred = _finite_pair(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    y_true, y_pred = _finite_pair(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def max_abs_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Maximum absolute error."""
    y_true, y_pred = _finite_pair(y_true, y_pred)
    return float(np.max(np.abs(y_true - y_pred)))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return a full metric bundle as a dictionary."""
    return {
        "mse": mse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "max_abs_error": max_abs_error(y_true, y_pred),
        "n_points": int(_finite_pair(y_true, y_pred)[0].size),
    }


def _finite_pair(y_true: np.ndarray, y_pred: np.ndarray):
    """Restrict a pair to jointly finite entries (handles seabed NaNs)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[finite], y_pred[finite]
