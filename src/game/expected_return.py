"""期望收益目標函數 (Expected Return) — GAME-02.

E[return(r, H)] = r · P(fill | r, H) - c(H)

其中 c(H) 為空置機會成本（等待 H 天的機會成本，可從融資成本或無風險利率推導）。
P(fill | r, H) 來自 GAME-01 的 hazard_rate_model.pkl。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from game.fill_probability import FillProbabilityPipeline


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
RATE_MIN_PCT: float = 0.01
RATE_MAX_PCT: float = 20.0


@dataclass(slots=True)
class ExpectedReturn:
    """期望收益計算結果。

    Fields
    ------
    r : float
        掛單利率（百分比，例如 5.0 表示 5%）。
    H : int
        等待窗口（天）。
    fill_probability : float
        P(fill | r, H) ∈ [0, 1]。
    opportunity_cost : float
        c(H) 空置機會成本。
    expected_return : float
        E[return(r, H)] = r · P(fill | r, H) - c(H)。
    """

    r: float
    H: int
    fill_probability: float
    opportunity_cost: float
    expected_return: float


class OpportunityCostModel:
    """空置機會成本 c(H) 模型。

    c(H) 可設為與 H 成正比的年化機會成本，預設參考無風險利率或融資成本。
    """

    def __init__(self, annual_rate_pct: float = 2.0) -> None:
        """annual_rate_pct: 年化機會成本（百分比，例如 2.0 表示 2%/年）。"""
        self.annual_rate_pct = float(annual_rate_pct)

    def __call__(self, H: int) -> float:
        """回傳等待 H 天的機會成本（百分比單位，與 r 同單位）。"""
        # c(H) = annual_rate * H / 252 (交易日換算)
        return self.annual_rate_pct * H / 252.0


class ExpectedReturnModel:
    """期望收益目標函數 E[return(r, H)] = r · P(fill | r, H) - c(H)。

    串接 GAME-01 FillProbabilityPipeline 取得 P(fill | r, H)。
    """

    def __init__(
        self,
        pipeline: FillProbabilityPipeline,
        cost_model: OpportunityCostModel | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.cost_model = cost_model or OpportunityCostModel()

    def expected_return(self, r: float, H: int) -> ExpectedReturn:
        """計算單一 (r, H) 的期望收益。"""
        r = float(r)
        H = int(H)
        result = self.pipeline.predict(r=r, features=None, H=H)
        fill_prob = float(result.fill_probability)
        cost = float(self.cost_model(H))
        er = r * fill_prob - cost
        return ExpectedReturn(
            r=r,
            H=H,
            fill_probability=fill_prob,
            opportunity_cost=cost,
            expected_return=float(er),
        )

    def expected_return_array(
        self, rates: np.ndarray | list[float], H: int
    ) -> np.ndarray:
        """批次計算多個 r 在固定 H 下的 E[return(r, H)]。"""
        rates_arr = np.asarray(rates, dtype=float).ravel()
        fill_probs = self.pipeline.scan_rates(rates_arr, features=None, H=H)
        costs = np.array([float(self.cost_model(H))] * rates_arr.shape[0])
        return rates_arr * fill_probs - costs


__all__ = [
    "DEFAULT_HORIZONS",
    "RATE_MIN_PCT",
    "RATE_MAX_PCT",
    "ExpectedReturn",
    "ExpectedReturnModel",
    "OpportunityCostModel",
]
