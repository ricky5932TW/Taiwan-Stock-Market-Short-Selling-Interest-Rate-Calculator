"""Regression & quantile metrics for Phase 2 (MODL-03).

Pure functions, no global state. All operate on 1-D float arrays.
"""

from __future__ import annotations

import numpy as np

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)


def pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float,
) -> float:
    """Mean pinball (quantile) loss for a single quantile level.

    ``L_q(y, yhat) = mean( max(q*(y-yhat), (q-1)*(y-yhat)) )``.
    Returns NaN when inputs are empty or contain no finite pairs.
    """
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return float("nan")
    diff = y[mask] - yhat[mask]
    q = float(quantile)
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    return float(np.mean(loss))


def multi_horizon_pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, float]:
    """Mean pinball loss per quantile, aggregated across all (horizon) rows supplied.

    ``y_true`` is a 1-D array of stacked targets across horizons. ``y_pred`` may be
    either 1-D (a point prediction evaluated against every requested quantile) or 2-D
    of shape ``(n_rows, len(quantiles))`` where column ``j`` is scored at ``quantiles[j]``.
    Returns a dict keyed ``pinball_q{level}`` plus ``pinball_mean`` (macro-average
    across the requested quantiles) for a single scalar model-selection objective.
    """
    pred_arr = np.asarray(y_pred, dtype=float)
    if pred_arr.ndim == 2 and pred_arr.shape[1] != len(quantiles):
        raise ValueError(
            f"2-D y_pred has {pred_arr.shape[1]} columns, expected {len(quantiles)} to match quantiles"
        )
    per_q: dict[str, float] = {}
    losses: list[float] = []
    for j, q in enumerate(quantiles):
        pred_col = pred_arr[:, j] if pred_arr.ndim == 2 else pred_arr
        val = pinball_loss(y_true, pred_col, q)
        per_q[f"pinball_q{q:g}"] = val
        if np.isfinite(val):
            losses.append(val)
    per_q["pinball_mean"] = float(np.mean(losses)) if losses else float("nan")
    return per_q


def quantile_crossing_rate(
    y_pred_quantiles: np.ndarray,
) -> float:
    """Fraction of rows where predicted quantiles are not monotonically non-decreasing.

    ``y_pred_quantiles`` has shape ``(n_rows, n_quantiles)`` with columns in ascending
    quantile order. A row is a crossing if any ``q[i] > q[i+1]`` (with a tiny tolerance).
    Returns a rate in ``[0, 1]``; NaN-free rows only are considered.
    """
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return 0.0
    finite_rows = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite_rows]
    if arr.shape[0] == 0:
        return 0.0
    diffs = np.diff(arr, axis=1)
    crossing = np.any(diffs < -1e-9, axis=1)
    return float(np.mean(crossing))


def empirical_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float,
) -> float:
    """Empirical coverage ``P(y_true <= y_pred)`` for a single quantile level."""
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(y[mask] <= yhat[mask]))


def calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float,
) -> float:
    """Absolute calibration error ``|coverage - quantile|`` for one level."""
    cov = empirical_coverage(y_true, y_pred, quantile)
    if not np.isfinite(cov):
        return float("nan")
    return float(abs(cov - float(quantile)))


def mean_calibration_error(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> float:
    """Macro-average absolute calibration error across quantile columns.

    ``y_pred_quantiles`` shape ``(n_rows, n_quantiles)``; columns in ``quantiles`` order.
    """
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return float("nan")
    errs: list[float] = []
    for j, q in enumerate(quantiles):
        if j >= arr.shape[1]:
            break
        e = calibration_error(y_true, arr[:, j], q)
        if np.isfinite(e):
            errs.append(e)
    return float(np.mean(errs)) if errs else float("nan")


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2 (1.0 = perfect, can be negative)."""
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return float("nan")
    y = y[mask]
    yhat = yhat[mask]
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error over finite pairs."""
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(y[mask] - yhat[mask])))


__all__ = [
    "DEFAULT_QUANTILES",
    "pinball_loss",
    "multi_horizon_pinball_loss",
    "quantile_crossing_rate",
    "empirical_coverage",
    "calibration_error",
    "mean_calibration_error",
    "r2_score",
    "mae",
]