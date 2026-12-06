"""期望收益目標函數 (Expected Return) — GAME-02.

年化等效期望收益公式（單位：%/yr，確保收益項與空置機會成本項同單位）：

    E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H)

其中：
  - r 為年化掛單利率（%/yr，例如 5.0 表示 5%/yr）
  - P(fill | r, H) 為在 H 個交易日內成交的累積機率（來自 GAME-01 hazard_rate_model.pkl）
  - c(H) = annual_rate_pct * (H / expected_loan_days) 為未成交時等待 H 天的
    年化等效機會成本（%/yr），其中 expected_loan_days（預設 20.0 交易日）代表
    單筆成交出借的預期借期，使等待更長窗口（H=20 vs H=1）能按比例反映空置成本。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from game.fill_probability import FillProbabilityPipeline


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
RATE_MIN_PCT: float = 0.01
RATE_MAX_PCT: float = 20.0
DEFAULT_EXPECTED_LOAN_DAYS: float = 20.0


@dataclass(slots=True)
class ExpectedReturn:
    """期望收益計算結果。

    Fields
    ------
    r : float
        掛單利率（年化百分比，例如 5.0 表示 5%/yr）。
    H : int
        等待窗口（交易日）。
    fill_probability : float
        P(fill | r, H) ∈ [0, 1]。
    opportunity_cost : float
        c(H) 未成交等待 H 天的年化等效機會成本（%/yr）。
    expected_return : float
        E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H)（%/yr）。
    """

    r: float
    H: int
    fill_probability: float
    opportunity_cost: float
    expected_return: float


class OpportunityCostModel:
    """空置機會成本 c(H) 模型（年化等效，單位 %/yr）。

    以 ``expected_loan_days``（預設 20 交易日）為標準借期，將等待 H 天未成交的
    機會成本換算為年化等效費率：
        c(H) = annual_rate_pct * (H / expected_loan_days)
    """

    def __init__(
        self,
        annual_rate_pct: float = 2.0,
        expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS,
    ) -> None:
        if expected_loan_days <= 0:
            raise ValueError(
                f"expected_loan_days must be > 0, got {expected_loan_days}"
            )
        self.annual_rate_pct = float(annual_rate_pct)
        self.expected_loan_days = float(expected_loan_days)

    def __call__(self, H: int) -> float:
        """回傳等待 H 天未成交的年化等效機會成本（%/yr，與 r 同單位）。"""
        return self.annual_rate_pct * (float(H) / self.expected_loan_days)


class ExpectedReturnModel:
    """期望收益目標函數：

        E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H)

    串接 GAME-01 FillProbabilityPipeline 取得 P(fill | r, H)，支援傳入實測特徵
    ``features``；當 ``features is None`` 時自動使用模型封裝的訓練期中位數特徵向量
    （``feature_medians``），避免以全零向量進行最佳化。
    """

    def __init__(
        self,
        pipeline: FillProbabilityPipeline,
        cost_model: OpportunityCostModel | None = None,
        default_features: np.ndarray | pd.DataFrame | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.cost_model = cost_model or OpportunityCostModel()
        self.default_features = default_features

    def _resolve_features(
        self, features: np.ndarray | pd.DataFrame | None
    ) -> np.ndarray | pd.DataFrame | None:
        return self.default_features if features is None else features

    def expected_return(
        self,
        r: float,
        H: int,
        *,
        features: np.ndarray | pd.DataFrame | None = None,
    ) -> ExpectedReturn:
        """計算單一 (r, H) 的年化等效期望收益（%/yr）。"""
        r = float(r)
        H = int(H)
        feat = self._resolve_features(features)
        result = self.pipeline.predict(r=r, features=feat, H=H)
        fill_prob = float(result.fill_probability)
        cost = float(self.cost_model(H))
        er = fill_prob * r - (1.0 - fill_prob) * cost
        return ExpectedReturn(
            r=r,
            H=H,
            fill_probability=fill_prob,
            opportunity_cost=cost,
            expected_return=float(er),
        )

    def expected_return_array(
        self,
        rates: np.ndarray | list[float],
        H: int,
        *,
        features: np.ndarray | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """批次計算多個 r 在固定 H 下的 E[R_ann(r, H)]（%/yr）。"""
        rates_arr = np.asarray(rates, dtype=float).ravel()
        feat = self._resolve_features(features)
        fill_probs = self.pipeline.scan_rates(rates_arr, features=feat, H=H)
        cost = float(self.cost_model(H))
        return fill_probs * rates_arr - (1.0 - fill_probs) * cost


__all__ = [
    "DEFAULT_HORIZONS",
    "DEFAULT_EXPECTED_LOAN_DAYS",
    "RATE_MIN_PCT",
    "RATE_MAX_PCT",
    "ExpectedReturn",
    "ExpectedReturnModel",
    "OpportunityCostModel",
]
