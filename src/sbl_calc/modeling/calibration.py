"""Multi-horizon joint quantile calibration (MODL-03).

We calibrate per-horizon residual quantiles on a calibration slice of the training
tail (strictly before the validation window) so that the empirical coverage of each
predicted quantile matches its nominal level. Two strategies are provided:

* ``calibrate_single_horizon``: per-horizon independent residual quantile offsets.
* ``calibrate_joint_horizon``: a single shared residual quantile applied across all
  horizons, then optional monotone sorting to remove cross-quantile crossing.

Both return additive correction terms applied to base point predictions to form
calibrated quantile predictions ``yhat_q = point + residual_quantile_q``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sbl_calc.modeling.metrics import (
    DEFAULT_QUANTILES,
    mean_calibration_error,
    quantile_crossing_rate,
)


def _residual_quantile_offsets(
    residuals: np.ndarray,
    quantiles: tuple[float, ...],
) -> np.ndarray:
    """Return additive offsets ``[n_quantiles]``.

    Supports both:
    * 1-D residuals ``(n_samples,)`` from a point prediction (``y - point``),
      computing ``quantile(res, q)`` for each ``q``.
    * 2-D per-quantile residuals ``(n_samples, n_quantiles)`` for CQR-style
      calibration on top of heteroscedastic base quantile predictions
      (``y[:, None] - base_q``), computing ``quantile(res[:, j], quantiles[j])``
      for each quantile column ``j``.
    """
    res = np.asarray(residuals, dtype=float)
    if res.ndim == 2:
        if res.shape[1] != len(quantiles):
            raise ValueError(
                f"2-D residuals column count ({res.shape[1]}) must match "
                f"len(quantiles) ({len(quantiles)})"
            )
        offsets = np.zeros(len(quantiles), dtype=float)
        for j, q in enumerate(quantiles):
            col = res[:, j]
            col = col[np.isfinite(col)]
            if col.size > 0:
                offsets[j] = float(np.quantile(col, q))
        return offsets
    res = res[np.isfinite(res)]
    if res.size == 0:
        return np.zeros(len(quantiles), dtype=float)
    return np.quantile(res, list(quantiles)).astype(float)


def calibrate_single_horizon(
    residuals_by_horizon: dict[int, np.ndarray],
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[int, np.ndarray]:
    """Per-horizon additive residual-quantile offsets.

    Args:
        residuals_by_horizon: mapping ``horizon -> residual array`` (y_true - point).
        quantiles: nominal quantile levels in ascending order.

    Returns:
        mapping ``horizon -> offsets[n_quantiles]``.
    """
    return {
        int(h): _residual_quantile_offsets(res, quantiles)
        for h, res in residuals_by_horizon.items()
    }


def calibrate_joint_horizon(
    residuals_by_horizon: dict[int, np.ndarray],
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> np.ndarray:
    """Single shared residual-quantile offset vector across all horizons.

    Pools every horizon's residuals (1-D point residuals or 2-D per-quantile
    CQR residuals), then computes one offset per quantile level.
    Returns ``offsets[n_quantiles]`` shared by all horizons.
    """
    pooled: list[np.ndarray] = []
    for res in residuals_by_horizon.values():
        arr = np.asarray(res, dtype=float)
        if arr.ndim == 2:
            if arr.shape[0] > 0:
                pooled.append(arr)
        else:
            arr = arr[np.isfinite(arr)]
            if arr.size:
                pooled.append(arr)
    if not pooled:
        return np.zeros(len(quantiles), dtype=float)
    all_res = np.concatenate(pooled, axis=0)
    return _residual_quantile_offsets(all_res, quantiles)


def apply_offsets(
    point_pred: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Apply additive offsets to 1-D point ``(n,)`` or 2-D base quantile ``(n, Q)`` predictions.

    Enforces monotone non-decreasing quantiles per row via rearrangement
    (``np.sort(..., axis=1)``) so the calibrated output has 0% quantile crossing
    without introducing upward bias.
    """
    base = np.asarray(point_pred, dtype=float)
    off = np.asarray(offsets, dtype=float).reshape(1, -1)
    if base.ndim == 1:
        q = base.reshape(-1, 1) + off
    elif base.ndim == 2:
        if base.shape[1] != off.shape[1]:
            raise ValueError(
                f"Base quantile columns ({base.shape[1]}) must match offsets ({off.shape[1]})"
            )
        q = base + off
    else:
        raise ValueError(f"Expected 1-D or 2-D predictions, got shape {base.shape}")
    return np.sort(q, axis=1)


def evaluate_calibration(
    y_true_by_horizon: dict[int, np.ndarray],
    q_pred_by_horizon: dict[int, np.ndarray],
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    """Compute joint + per-horizon crossing rate and mean calibration error.

    Args:
        y_true_by_horizon: ``horizon -> y_true array``.
        q_pred_by_horizon: ``horizon -> q_pred array[n_rows, n_quantiles]``.
        quantiles: nominal levels matching the q_pred columns.

    Returns:
        dict with ``crossing_rate`` (pooled), ``mean_calibration_error`` (pooled),
        and per-horizon breakdowns.
    """
    all_true: list[np.ndarray] = []
    all_q: list[np.ndarray] = []
    per_h: dict[str, Any] = {}
    for h in sorted(y_true_by_horizon):
        yt = np.asarray(y_true_by_horizon[h], dtype=float)
        qp = np.asarray(q_pred_by_horizon[h], dtype=float)
        mask = np.isfinite(yt)
        yt = yt[mask]
        qp = qp[mask] if qp.ndim == 2 else qp
        if yt.size == 0:
            continue
        all_true.append(yt)
        all_q.append(qp)
        per_h[f"H{h}"] = {
            "crossing_rate": quantile_crossing_rate(qp),
            "mean_calibration_error": mean_calibration_error(yt, qp, quantiles),
        }
    if all_true:
        pooled_true = np.concatenate(all_true)
        pooled_q = np.concatenate(all_q, axis=0)
        pooled = {
            "crossing_rate": quantile_crossing_rate(pooled_q),
            "mean_calibration_error": mean_calibration_error(pooled_true, pooled_q, quantiles),
        }
    else:
        pooled = {"crossing_rate": float("nan"), "mean_calibration_error": float("nan")}
    return {"pooled": pooled, "per_horizon": per_h}


__all__ = [
    "calibrate_single_horizon",
    "calibrate_joint_horizon",
    "apply_offsets",
    "evaluate_calibration",
]