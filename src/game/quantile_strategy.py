"""保守／平衡／積極分位策略 — GAME-02.

基於期望收益最佳化輸出的 r*(H)，依分位點調整產出三種策略：
- 保守：高利率（較低成交機率、較高單筆利息），分位點較低（如 10% 成交機率分位）。
- 平衡：中位數，分位點 50%。
- 積極：低利率（較高成交機率、較低單筆利息），分位點較高（如 90% 成交機率分位）。

各策略輸出推薦利率與預期成交率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from game.expected_return import DEFAULT_HORIZONS, ExpectedReturnModel
from game.optimizer import OptimalRate, optimize_r


QuantileName = Literal["conservative", "balanced", "aggressive"]

# 預設分位點：對應「成交機率分位」（越低越保守、利率越高）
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
        成交機率分位點（0~1）。
    r_recommended : float
        推薦掛單利率（百分比）。
    expected_fill_rate : float
        預期成交率 P(fill | r, H)。
    expected_return : float
        E[return(r, H)]。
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
    quantiles: dict[QuantileName, float] | None = None,
    rate_min: float = 0.01,
    rate_max: float = 20.0,
) -> dict[QuantileName, QuantileStrategy]:
    """為給定 H 建構保守／平衡／積極三種分位策略。

    策略邏輯：針對期望收益曲線 E[return(r, H)]，在 r*(H) 附近尋找使
    P(fill | r, H) 落在指定分位點的利率。保守策略選較高利率（較低成交
    機率），積極策略選較低利率（較高成交機率）。
    """
    if quantiles is None:
        quantiles = DEFAULT_QUANTILES

    H = int(H)
    # 基準最佳利率。
    opt = optimize_r(model, H, rate_min=rate_min, rate_max=rate_max)
    r_star = opt.r_star
    p_star = model.expected_return(r_star, H).fill_probability

    strategies: dict[QuantileName, QuantileStrategy] = {}
    for name, q in quantiles.items():
        # 目標成交機率分位：在 [p_star * (1-q), p_star * (1+q)] 附近尋找。
        # 保守 (q 小): 較高利率、較低成交機率；積極 (q 大): 較低利率、較高成交機率。
        target_fill = float(np.clip(p_star * (1.0 + (q - 0.5) * 0.8), 0.0, 1.0))

        # 在 [rate_min, rate_max] 上尋找使 P(fill|r,H) 最接近 target_fill 的 r。
        # P(fill|r,H) 隨 r 遞減，故可用二分搜尋。
        lo, hi = rate_min, rate_max
        for _ in range(60):
            mid = (lo + hi) / 2.0
            p_mid = model.expected_return(mid, H).fill_probability
            if p_mid > target_fill:
                # 成交機率過高 → 需調高利率以降低成交機率
                lo = mid
            else:
                hi = mid
        r_rec = (lo + hi) / 2.0
        er = model.expected_return(r_rec, H)
        strategies[name] = QuantileStrategy(
            name=name,
            quantile=float(q),
            r_recommended=float(r_rec),
            expected_fill_rate=float(er.fill_probability),
            expected_return=float(er.expected_return),
        )

    return strategies


def build_all_horizons_strategies(
    model: ExpectedReturnModel,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    *,
    quantiles: dict[QuantileName, float] | None = None,
) -> dict[int, dict[QuantileName, QuantileStrategy]]:
    """對所有 H 建構分位策略，回傳 {H: {name: QuantileStrategy}}。"""
    return {
        h: build_quantile_strategies(model, h, quantiles=quantiles) for h in horizons
    }


__all__ = [
    "QuantileStrategy",
    "DEFAULT_QUANTILES",
    "build_quantile_strategies",
    "build_all_horizons_strategies",
]
