"""跨週期單約束投影 (Monotonic Projection) — GAME-01.

對任一掛單利率 r，在 H ∈ {1, 3, 5, 20} 上強制
P(fill | r, H) 嚴格單調遞增（等待窗口越長，成交機率越高）。

支援兩種模式：
1. "projection" — 後處理投影：對輸出機率向量做非遞減排序校正。
2. "isotonic" — isotonic regression 預處理：用 sklearn.isotonic.IsotonicRegression
   在 H 軸上強制單約束。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
ProjectionMode = Literal["projection", "isotonic"]


@dataclass(slots=True)
class MonotonicProjectionResult:
    """Result of monotonic projection.

    Fields
    ------
    fixed_probs : np.ndarray
        Monotonicity-corrected probabilities (non-decreasing in H).
    violations : list[tuple[int, float, float]]
        (index_in_H, original_value, fixed_value) for each entry that changed.
    is_monotonic : bool
        Whether the original input was already monotonic.
    mode : str
        The projection mode used ("projection" or "isotonic").
    """

    fixed_probs: np.ndarray
    violations: list[tuple[int, float, float]] = field(default_factory=list)
    is_monotonic: bool = True
    mode: str = "projection"


def _is_monotonic_nondecreasing(values: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all(np.diff(values) >= -tol))


def enforce_monotonicity(
    probs: np.ndarray | list[float],
    H_values: tuple[int, ...] | list[int] | np.ndarray | None = None,
    *,
    mode: ProjectionMode = "projection",
) -> MonotonicProjectionResult:
    """Force P(fill | r, H) to be non-decreasing in H.

    Parameters
    ----------
    probs : array-like, shape (n_H,)
        Raw fill probabilities for each horizon, aligned with H_values order.
    H_values : array-like of int, optional
        Horizon values aligned with probs. Defaults to (1, 3, 5, 20).
    mode : {"projection", "isotonic"}
        "projection": simple non-decreasing排序投影 (pool adjacent violators style).
        "isotonic": sklearn IsotonicRegression on H axis.

    Returns
    -------
    MonotonicProjectionResult
    """
    probs_arr = np.asarray(probs, dtype=float).ravel()
    n = probs_arr.shape[0]

    if H_values is None:
        H_values = list(DEFAULT_HORIZONS[:n])
    H_arr = np.asarray(H_values, dtype=float).ravel()
    if H_arr.shape[0] != n:
        raise ValueError(
            f"H_values length {H_arr.shape[0]} != probs length {n}"
        )

    # Sort by H so projection is along increasing horizon order.
    order = np.argsort(H_arr, kind="mergesort")
    probs_sorted = probs_arr[order]

    already_monotonic = _is_monotonic_nondecreasing(probs_sorted)

    if mode == "isotonic":
        iso = IsotonicRegression(
            y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
        )
        fixed_sorted = iso.fit_transform(H_arr[order], probs_sorted)
    else:
        # Non-decreasing projection: cumulative max (pool adjacent violators).
        fixed_sorted = np.maximum.accumulate(probs_sorted)

    # Map back to original H order.
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)
    fixed_probs = fixed_sorted[inv_order]

    # Record violations: original vs fixed where they differ (beyond tolerance).
    violations: list[tuple[int, float, float]] = []
    for i in range(n):
        orig = float(probs_arr[i])
        fx = float(fixed_probs[i])
        if abs(orig - fx) > 1e-12:
            violations.append((i, orig, fx))

    return MonotonicProjectionResult(
        fixed_probs=fixed_probs,
        violations=violations,
        is_monotonic=already_monotonic and len(violations) == 0,
        mode=mode,
    )


def isotonic_project(
    probs: np.ndarray | list[float],
    H_values: tuple[int, ...] | list[int] | np.ndarray | None = None,
) -> MonotonicProjectionResult:
    """Convenience: isotonic regression projection along the H axis."""
    return enforce_monotonicity(probs, H_values, mode="isotonic")


__all__ = [
    "DEFAULT_HORIZONS",
    "MonotonicProjectionResult",
    "ProjectionMode",
    "enforce_monotonicity",
    "isotonic_project",
]
