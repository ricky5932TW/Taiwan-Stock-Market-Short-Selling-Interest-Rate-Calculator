"""一維優化求解 r*(H) — GAME-02.

r*(H) = argmax_r E[return(r, H)]，在 r ∈ [0.01%, 20%] 範圍內穩定收斂。
支援 golden section search 與 grid search 兩種方法。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from game.expected_return import (
    DEFAULT_HORIZONS,
    ExpectedReturnModel,
    RATE_MAX_PCT,
    RATE_MIN_PCT,
)


@dataclass(slots=True)
class OptimalRate:
    """最佳平衡點利率結果。

    Fields
    ------
    H : int
        等待窗口（天）。
    r_star : float
        最佳掛單利率 r*(H)（百分比）。
    expected_return_max : float
        E[return(r*(H), H)] 的最大值。
    """

    H: int
    r_star: float
    expected_return_max: float


def golden_section_search(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> tuple[float, float]:
    """Golden section search for unimodal function maximization on [a, b].

    Returns (x_opt, f_opt).
    """
    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0  # 1/phi ≈ 0.618
    phi = (1.0 + np.sqrt(5.0)) / 2.0  # phi ≈ 1.618

    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = func(c)
    fd = func(d)

    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if fc > fd:
            b = d
            d = c
            fd = fc
            c = b - inv_phi * (b - a)
            fc = func(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + inv_phi * (b - a)
            fd = func(d)

    x_opt = (a + b) / 2.0
    f_opt = func(x_opt)
    return x_opt, f_opt


def grid_search(
    func: Callable[[float], float],
    a: float,
    b: float,
    n_points: int = 401,
) -> tuple[float, float]:
    """Grid search for function maximization on [a, b].

    Returns (x_opt, f_opt). Used as an independent cross-check for golden section.
    """
    grid = np.linspace(a, b, n_points)
    vals = np.array([func(float(x)) for x in grid], dtype=float)
    idx = int(np.argmax(vals))
    return float(grid[idx]), float(vals[idx])


def optimize_r(
    model: ExpectedReturnModel,
    H: int,
    *,
    method: str = "golden",
    rate_min: float = RATE_MIN_PCT,
    rate_max: float = RATE_MAX_PCT,
) -> OptimalRate:
    """求解 r*(H) = argmax_r E[return(r, H)]。

    Parameters
    ----------
    model : ExpectedReturnModel
        期望收益目標函數模型（已串接 GAME-01 風險函數）。
    H : int
        等待窗口（天）。
    method : {"golden", "grid"}
        優化方法。預設 "golden"；"grid" 作為獨立交叉檢查。
    rate_min, rate_max : float
        利率搜尋範圍（百分比），預設 [0.01%, 20%]（Phase 1 D-03）。
    """
    H = int(H)
    if not (RATE_MIN_PCT <= rate_min < rate_max <= RATE_MAX_PCT):
        raise ValueError(f"Invalid rate bounds: [{rate_min}, {rate_max}]")

    def obj(r: float) -> float:
        return float(model.expected_return(r, H).expected_return)

    if method == "golden":
        r_star, er_max = golden_section_search(obj, rate_min, rate_max)
    elif method == "grid":
        r_star, er_max = grid_search(obj, rate_min, rate_max)
    else:
        raise ValueError(f"Unknown method: {method!r}; expected 'golden' or 'grid'")

    # Clip to bounds for safety.
    r_star = float(np.clip(r_star, rate_min, rate_max))
    return OptimalRate(
        H=H,
        r_star=r_star,
        expected_return_max=float(er_max),
    )


def optimize_all_horizons(
    model: ExpectedReturnModel,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    *,
    method: str = "golden",
) -> dict[int, OptimalRate]:
    """對所有 H 求解 r*(H)，回傳 {H: OptimalRate}。"""
    return {h: optimize_r(model, h, method=method) for h in horizons}


__all__ = [
    "OptimalRate",
    "golden_section_search",
    "grid_search",
    "optimize_r",
    "optimize_all_horizons",
]
