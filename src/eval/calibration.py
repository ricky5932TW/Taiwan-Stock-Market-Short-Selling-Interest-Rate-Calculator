"""Walk-Forward Out-of-Fold calibration curve + PIT histogram (EVAL-01).

Computes calibration curves and Probability Integral Transform (PIT) histograms
strictly from Walk-Forward Out-of-Fold predictions. Training in-sample
predictions are never used — this avoids optimistic bias in calibration
assessment.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "calibration_curve",
    "pit_histogram",
]


def _compute_crossing_rate(arr: np.ndarray) -> float:
    """Fraction of rows where predicted quantiles are not monotonically non-decreasing."""
    if arr.ndim != 2 or arr.shape[1] < 2:
        return 0.0
    finite = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite):
        return 0.0
    diffs = np.diff(arr[finite], axis=1)
    return float(np.mean(np.any(diffs < -1e-9, axis=1)))


def calibration_curve(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Empirical coverage vs nominal quantile for each level.

    Evaluates predictions in their raw quantile column order without silently
    sorting away quantile crossings, and reports the raw ``crossing_rate``.
    All inputs must be Out-of-Fold predictions — in-sample predictions must
    never be passed here.
    """
    y = np.asarray(y_true, dtype=float)
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    crossing_rate = _compute_crossing_rate(arr)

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
        "crossing_rate": crossing_rate,
        "n_levels": len(per_level),
    }


def pit_histogram(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    n_bins: int = 10,
    random_state: int = 20250101,
) -> dict[str, Any]:
    """PIT (Probability Integral Transform) histogram from quantile predictions.

    Evaluates predicted quantiles without silently sorting away crossings;
    records ``crossing_rate`` and excludes any crossed rows from PIT
    interpolation so crossings are never hidden. For tail observations below
    the lowest quantile or above the highest quantile (and exact quantile ties),
    uses deterministic uniform interpolation over ``[0, q_0]`` or ``[q_{-1}, 1]``
    to avoid artificial point-mass spikes.
    """
    y = np.asarray(y_true, dtype=float)
    arr = np.asarray(y_pred_quantiles, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_levels = arr.shape[1]
    qs = np.asarray(quantiles[:n_levels], dtype=float)

    finite = np.isfinite(y) & np.all(np.isfinite(arr), axis=1)
    y_f = y[finite]
    arr_f = arr[finite]

    if len(y_f) == 0:
        return {"counts": [], "bin_edges": [], "n": 0, "crossing_rate": 0.0, "pit_values": []}

    crossing_rate = _compute_crossing_rate(arr_f)
    if n_levels >= 2:
        non_crossed = ~np.any(np.diff(arr_f, axis=1) < -1e-9, axis=1)
        y_f = y_f[non_crossed]
        arr_f = arr_f[non_crossed]

    n = len(y_f)
    if n == 0:
        return {
            "counts": [0] * n_bins,
            "bin_edges": np.linspace(0.0, 1.0, n_bins + 1).tolist(),
            "n": 0,
            "crossing_rate": crossing_rate,
            "pit_values": [],
        }

    rng = np.random.default_rng(random_state)
    u_rand = rng.uniform(0.0, 1.0, size=n)
    pit_arr = np.empty(n, dtype=float)

    below = y_f <= arr_f[:, 0]
    above = y_f >= arr_f[:, -1]
    mid = (~below) & (~above)

    # Uniform tail interpolation: [0, q0] and [q_{-1}, 1.0].
    pit_arr[below] = u_rand[below] * qs[0]
    pit_arr[above] = qs[-1] + u_rand[above] * (1.0 - qs[-1])

    if np.any(mid) and n_levels >= 2:
        y_m = y_f[mid]
        a_m = arr_f[mid]
        u_m = u_rand[mid]
        # Number of quantile grid points strictly <= y_m gives the left bracket index + 1.
        idx = np.sum(a_m <= y_m[:, None], axis=1) - 1
        idx = np.clip(idx, 0, n_levels - 2)
        rows_idx = np.arange(len(y_m))
        x0 = a_m[rows_idx, idx]
        x1 = a_m[rows_idx, idx + 1]
        q0 = qs[idx]
        q1 = qs[idx + 1]
        span = x1 - x0
        frac = np.where(span > 1e-12, (y_m - x0) / np.where(span > 1e-12, span, 1.0), u_m)
        pit_arr[mid] = q0 + np.clip(frac, 0.0, 1.0) * (q1 - q0)

    counts, bin_edges = np.histogram(pit_arr, bins=n_bins, range=(0.0, 1.0))
    return {
        "counts": counts.tolist(),
        "bin_edges": bin_edges.tolist(),
        "n": int(len(pit_arr)),
        "crossing_rate": crossing_rate,
        "pit_values": pit_arr.tolist(),
    }
