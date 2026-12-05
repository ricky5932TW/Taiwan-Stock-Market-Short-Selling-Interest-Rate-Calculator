"""Walk-Forward Out-of-Fold calibration curve + PIT histogram (EVAL-01).

Computes calibration curves and Probability Integral Transform (PIT) histograms
strictly from Walk-Forward Out-of-Fold predictions. Training in-sample
predictions are never used — this avoids optimistic bias in calibration
assessment.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.modeling.metrics import empirical_coverage, calibration_error

__all__ = [
    "calibration_curve",
    "pit_histogram",
]


def calibration_curve(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Empirical coverage vs nominal quantile for each level.

    Returns per-level coverage, calibration error |coverage - q|, and pooled
    mean calibration error. All inputs must be Out-of-Fold predictions —
    in-sample predictions must never be passed here.
    """
    y = np.asarray(y_true, dtype=float)
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    per_level: list[dict[str, float]] = []
    errs: list[float] = []
    for j, q in enumerate(quantiles):
        if j >= arr.shape[1]:
            break
        col = arr[:, j]
        mask = np.isfinite(y) & np.isfinite(col)
        y_f = y[mask]
        col_f = col[mask]
        if len(y_f) == 0:
            per_level.append(
                {
                    "quantile": float(q),
                    "coverage": float("nan"),
                    "calibration_error": float("nan"),
                    "n": 0,
                }
            )
            continue
        coverage = float(np.mean(y_f <= col_f))
        err = abs(coverage - float(q))
        per_level.append(
            {
                "quantile": float(q),
                "coverage": coverage,
                "calibration_error": err,
                "n": int(len(y_f)),
            }
        )
        errs.append(err)
    mean_calibration_error = float(np.mean(errs)) if errs else float("nan")
    return {
        "per_level": per_level,
        "mean_calibration_error": mean_calibration_error,
        "n_levels": len(per_level),
    }


def pit_histogram(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    n_bins: int = 10,
) -> dict[str, Any]:
    """PIT (Probability Integral Transform) histogram from quantile predictions.

    For each observation, the PIT value is estimated by interpolating the
    empirical CDF implied by the predicted quantiles at the true value. A
    well-calibrated model yields a uniform PIT histogram. Inputs must be
    Out-of-Fold predictions only.
    """
    y = np.asarray(y_true, dtype=float)
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_levels = arr.shape[1]
    qs = np.asarray(quantiles[:n_levels], dtype=float)

    # Sort quantile columns ascending (defensive against crossing).
    order = np.argsort(arr, axis=1)
    arr_sorted = np.take_along_axis(arr, order, axis=1)
    qs_sorted = np.sort(qs)

    pit_values: list[float] = []
    for i in range(len(y)):
        yi = y[i]
        if not np.isfinite(yi):
            continue
        row = arr_sorted[i]
        qrow = qs_sorted
        # Interpolate: find where yi falls within the predicted quantile grid.
        if yi <= row[0]:
            pit = float(qrow[0]) * 0.5  # below lowest quantile -> half of q0
        elif yi >= row[-1]:
            pit = float(1.0 - (1.0 - qrow[-1]) * 0.5)  # above highest -> 1 - half gap
        else:
            # Linear interpolation between bracketing quantiles.
            j = int(np.searchsorted(row, yi, side="right") - 1)
            j = max(0, min(j, n_levels - 2))
            x0, x1 = row[j], row[j + 1]
            q0, q1 = qrow[j], qrow[j + 1]
            if x1 == x0:
                pit = float(q0)
            else:
                pit = float(q0 + (yi - x0) * (q1 - q0) / (x1 - x0))
        pit_values.append(pit)

    pit_arr = np.asarray(pit_values, dtype=float)
    if len(pit_arr) == 0:
        return {"counts": [], "bin_edges": [], "n": 0}
    counts, bin_edges = np.histogram(pit_arr, bins=n_bins, range=(0.0, 1.0))
    return {
        "counts": counts.tolist(),
        "bin_edges": bin_edges.tolist(),
        "n": int(len(pit_arr)),
        "pit_values": pit_values,
    }
