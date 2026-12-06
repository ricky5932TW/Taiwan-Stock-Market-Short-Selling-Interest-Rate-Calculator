"""跨週期單約束投影 (Monotonic Projection) — GAME-01.

對任一掛單利率 r，在 H ∈ {1, 3, 5, 20} 上強制
P(fill | r, H) 非遞減（等待窗口越長，成交機率越高）；
並支援在利率軸 r 上強制 P(fill | r, H) 非遞增（掛單利率越高，成交機率越低）。

支援兩種模式：
1. "isotonic"（預設）— 使用 sklearn.isotonic.IsotonicRegression（真正 PAVA
   演算法）在 H 軸上做 L2 最佳非遞減投影。
2. "projection" — 簡單累積最大值（cumulative max: np.maximum.accumulate），
   保留作輕量對照模式（注意：非 PAVA，會向上推高機率）。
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
        The projection mode used ("isotonic" or "projection").
    """

    fixed_probs: np.ndarray
    violations: list[tuple[int, float, float]] = field(default_factory=list)
    is_monotonic: bool = True
    mode: str = "isotonic"


def _is_monotonic_nondecreasing(values: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all(np.diff(values) >= -tol))


def _is_monotonic_nonincreasing(values: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all(np.diff(values) <= tol))


def enforce_monotonicity(
    probs: np.ndarray | list[float],
    H_values: tuple[int, ...] | list[int] | np.ndarray | None = None,
    *,
    mode: ProjectionMode = "isotonic",
) -> MonotonicProjectionResult:
    """Force P(fill | r, H) to be non-decreasing in H.

    Parameters
    ----------
    probs : array-like, shape (n_H,)
        Raw fill probabilities for each horizon, aligned with H_values order.
    H_values : array-like of int, optional
        Horizon values aligned with probs. Defaults to (1, 3, 5, 20).
    mode : {"isotonic", "projection"}
        "isotonic" (default): true Pool Adjacent Violators Algorithm (PAVA)
            via sklearn.isotonic.IsotonicRegression on H axis.
        "projection": cumulative max (np.maximum.accumulate); not PAVA.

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

    if n == 0:
        return MonotonicProjectionResult(
            fixed_probs=probs_arr.copy(),
            violations=[],
            is_monotonic=True,
            mode=mode,
        )

    # Sort by H so projection is along increasing horizon order.
    order = np.argsort(H_arr, kind="mergesort")
    probs_sorted = np.clip(probs_arr[order], 0.0, 1.0)

    already_monotonic = _is_monotonic_nondecreasing(probs_sorted)

    if mode == "isotonic":
        if n == 1:
            fixed_sorted = probs_sorted.copy()
        else:
            iso = IsotonicRegression(
                y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
            )
            fixed_sorted = iso.fit_transform(H_arr[order], probs_sorted)
    elif mode == "projection":
        # Cumulative-max upper envelope (not PAVA).
        fixed_sorted = np.maximum.accumulate(probs_sorted)
    else:
        raise ValueError(
            f"Unknown mode: {mode!r}; expected 'isotonic' or 'projection'"
        )

    # Map back to original H order.
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)
    fixed_probs = np.clip(fixed_sorted[inv_order], 0.0, 1.0)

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


def enforce_monotone_decreasing(
    probs: np.ndarray | list[float],
    rates: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Force P(fill | r, H) to be non-increasing in ask rate r via isotonic PAVA."""
    probs_arr = np.asarray(probs, dtype=float).ravel()
    n = probs_arr.shape[0]
    if n <= 1:
        return np.clip(probs_arr, 0.0, 1.0)

    if rates is None:
        rates_arr = np.arange(n, dtype=float)
    else:
        rates_arr = np.asarray(rates, dtype=float).ravel()
        if rates_arr.shape[0] != n:
            raise ValueError(
                f"rates length {rates_arr.shape[0]} != probs length {n}"
            )

    order = np.argsort(rates_arr, kind="mergesort")
    probs_sorted = np.clip(probs_arr[order], 0.0, 1.0)
    if _is_monotonic_nonincreasing(probs_sorted):
        fixed_sorted = probs_sorted
    else:
        iso = IsotonicRegression(
            y_min=0.0, y_max=1.0, increasing=False, out_of_bounds="clip"
        )
        fixed_sorted = iso.fit_transform(rates_arr[order], probs_sorted)

    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)
    return np.clip(fixed_sorted[inv_order], 0.0, 1.0)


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
    "enforce_monotone_decreasing",
    "isotonic_project",
]
