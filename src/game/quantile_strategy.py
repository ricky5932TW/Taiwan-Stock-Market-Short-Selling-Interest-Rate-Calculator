"""保守／平衡／積極分位策略 — GAME-02.

基於單調非遞增的成交機率曲線 P(fill | r, H) 與期望收益曲線 E[R_ann(r, H)]，
在滿足 ER >= 0（且維持高效率前沿 ER >= alpha * ER_max）的安全區間內，
產出三種策略：
- conservative（保守，q=0.10）：較低掛單利率（r <= r*）、較高成交機率，優先確保成交確定性。
- balanced（平衡，q=0.50）：錨定最佳化利率 r*(H)，最大化年化等效期望收益。
- aggressive（積極，q=0.90）：較高掛單利率（r >= r*）、較低成交機率，追求更高單筆出借費率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from game.expected_return import (
    DEFAULT_HORIZONS,
    ExpectedReturnModel,
    RATE_MAX_PCT,
    RATE_MIN_PCT,
)


QuantileName = Literal["conservative", "balanced", "aggressive"]

# 預設分位點：對應「掛單積極度／利率分位」（越低越保守、利率越低、成交率越高）
DEFAULT_QUANTILES: dict[QuantileName, float] = {
    "conservative": 0.10,
    "balanced": 0.50,
    "aggressive": 0.90,
}


@dataclass(slots=True)
class QuantileStrategy:
    """單一分位策略建議。

    Fields
    ------
    name : str
        策略名稱（conservative / balanced / aggressive）。
    quantile : float
        掛單利率積極度分位點（0~1；越低越保守、利率越低、成交機率越高）。
    r_recommended : float
        推薦掛單利率（百分比）。
    expected_fill_rate : float
        預期成交率 P(fill | r, H)。
    expected_return : float
        E[R_ann(r, H)]（%/yr）。
    """

    name: str
    quantile: float
    r_recommended: float
    expected_fill_rate: float
    expected_return: float


def build_quantile_strategies(
    model: ExpectedReturnModel,
    H: int,
    *,
    features: np.ndarray | pd.DataFrame | None = None,
    quantiles: dict[QuantileName, float] | None = None,
    rate_min: float = RATE_MIN_PCT,
    rate_max: float = RATE_MAX_PCT,
    er_floor_ratio: float = 0.70,
    n_grid: int = 401,
) -> dict[QuantileName, QuantileStrategy]:
    """為給定 H 建構保守／平衡／積極三種分位策略。

    在單調非遞增的 P(fill | r, H) 網格上：
    1. 定位最大期望收益點 r*(H)（balanced 錨點）。
    2. 施加 ER >= 0 與 ER >= er_floor_ratio * ER_max 護欄（當 ER_max > 0 時），
       防止 conservative 退化至 0.01% 或 aggressive 退化至 20.0% 且 ER < 0。
    3. 在安全前沿區間 [r_cons_min, r_agg_max] 內，依分位點 q 於成交機率軸
       線性插值定位對應利率，嚴格保證：
         conservative.r <= balanced.r <= aggressive.r
         conservative.fill >= balanced.fill >= aggressive.fill
    """
    if quantiles is None:
        quantiles = DEFAULT_QUANTILES

    H = int(H)
    grid = np.linspace(rate_min, rate_max, n_grid)
    feat = model._resolve_features(features)
    probs = model.pipeline.scan_rates(grid, features=feat, H=H)
    cost = float(model.cost_model(H))
    ers = probs * grid - (1.0 - probs) * cost

    star_idx = int(np.argmax(ers))
    er_max = float(ers[star_idx])
    p_star = float(probs[star_idx])

    if er_max > 0.0:
        er_threshold = max(0.0, er_floor_ratio * er_max)
        feasible_mask = ers >= er_threshold
    else:
        # Even if ER_max <= 0 (e.g., very high opportunity cost), stay near r*
        # rather than jumping to extreme boundaries.
        feasible_mask = ers >= (er_max - 0.15 * abs(er_max) - 1e-6)

    feasible_idx = np.flatnonzero(feasible_mask)
    if feasible_idx.size == 0:
        feasible_idx = np.array([star_idx], dtype=int)

    # Restrict to contiguous feasible interval around star_idx for clean ordering.
    lo_idx = int(feasible_idx[0])
    hi_idx = int(feasible_idx[-1])
    if lo_idx > star_idx:
        lo_idx = star_idx
    if hi_idx < star_idx:
        hi_idx = star_idx

    p_high = float(probs[lo_idx])  # highest fill prob in feasible region (lowest r)
    p_low = float(probs[hi_idx])   # lowest fill prob in feasible region (highest r)

    strategies: dict[QuantileName, QuantileStrategy] = {}
    for name, q in quantiles.items():
        qf = float(np.clip(q, 0.0, 1.0))
        if abs(qf - 0.5) < 1e-12:
            idx = star_idx
        elif qf < 0.5:
            # Conservative side: lower ask rate r in [r_lo, r_star], higher fill prob p in [p_star, p_high].
            t = (0.5 - qf) / 0.5  # 0 at q=0.5 -> 1 at q=0.0
            target_p = p_star + t * (p_high - p_star)
            sub_probs = probs[lo_idx : star_idx + 1]
            # Pick grid point closest to target_p on [lo_idx, star_idx].
            rel = int(np.argmin(np.abs(sub_probs - target_p)))
            idx = lo_idx + rel
        else:
            # Aggressive side: higher ask rate r in [r_star, r_hi], lower fill prob p in [p_low, p_star].
            t = (qf - 0.5) / 0.5  # 0 at q=0.5 -> 1 at q=1.0
            target_p = p_star - t * (p_star - p_low)
            sub_probs = probs[star_idx : hi_idx + 1]
            rel = int(np.argmin(np.abs(sub_probs - target_p)))
            idx = star_idx + rel

        strategies[name] = QuantileStrategy(
            name=name,
            quantile=float(q),
            r_recommended=float(grid[idx]),
            expected_fill_rate=float(probs[idx]),
            expected_return=float(ers[idx]),
        )

    return strategies


def build_all_horizons_strategies(
    model: ExpectedReturnModel,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    *,
    features: np.ndarray | pd.DataFrame | None = None,
    quantiles: dict[QuantileName, float] | None = None,
) -> dict[int, dict[QuantileName, QuantileStrategy]]:
    """對所有 H 建構分位策略，回傳 {H: {name: QuantileStrategy}}。"""
    return {
        h: build_quantile_strategies(
            model, h, features=features, quantiles=quantiles
        )
        for h in horizons
    }


__all__ = [
    "QuantileStrategy",
    "DEFAULT_QUANTILES",
    "build_quantile_strategies",
    "build_all_horizons_strategies",
]
