"""兩組基線策略 (Baselines) — GAME-03 回測.

1. 歷史均價策略 (naive): 以歷史回看窗口內的加權平均費率作為推薦利率。
2. 固定分位策略 (quantile): 以固定分位點（預設 50%）的歷史費率作為推薦利率。

兩組基線皆支援 H ∈ {1, 3, 5, 20}，且嚴格使用 ≤ t 的歷史資訊（Zero-Leakage）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from sbl_calc.config import HORIZONS


StrategyName = Literal["naive", "quantile"]


@dataclass(slots=True)
class BaselineRate:
    """基線推薦利率結果。

    Fields
    ------
    strategy : str
        "naive" 或 "quantile"。
    H : int
        等待窗口（天）。
    r : float
        推薦掛單利率（百分比）。
    lookback_days : int
        歷史回看窗口（天）。
    """

    strategy: str
    H: int
    r: float
    lookback_days: int


class HistoricalMeanBaseline:
    """歷史均價策略。

    對每個交易日 t，回看 [t-lookback, t] 內有成交的 SBL 日，取其加權平均
    費率（以成交股數為權重）作為推薦利率。若窗口內無成交，則退回至
    全歷史均值或上限 20%。
    """

    def __init__(self, lookback_days: int = 60) -> None:
        self.lookback_days = int(lookback_days)

    def recommend(
        self,
        df: pd.DataFrame,
        current_date: str,
        H: int,
        *,
        rate_col: str = "vwap_rate",
        shares_col: str = "total_shares",
    ) -> float:
        """回傳 current_date 之前 lookback_days 內的歷史加權平均費率。"""
        df_sorted = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        if current_date not in set(df_sorted["trade_date"].values):
            # 找最接近的前一個交易日
            past = df_sorted[df_sorted["trade_date"] <= current_date]
            if past.empty:
                return 20.0
            current_date = str(past["trade_date"].iloc[-1])

        pos = int(df_sorted.index[df_sorted["trade_date"] == current_date][0])
        start = max(0, pos - self.lookback_days)
        window = df_sorted.iloc[start : pos + 1]

        rate = pd.to_numeric(window[rate_col], errors="coerce")
        shares = pd.to_numeric(window[shares_col], errors="coerce").fillna(0.0)
        has_trade = (shares > 0) & rate.notna()

        if has_trade.sum() == 0:
            # 無成交：退回全歷史均值
            hist_rate = pd.to_numeric(df_sorted[rate_col], errors="coerce")
            hist_shares = pd.to_numeric(df_sorted[shares_col], errors="coerce").fillna(0.0)
            hist_has = (hist_shares > 0) & hist_rate.notna()
            if hist_has.sum() == 0:
                return 20.0
            return float(
                (hist_rate[hist_has] * hist_shares[hist_has]).sum()
                / hist_shares[hist_has].sum()
            )

        return float(
            (rate[has_trade] * shares[has_trade]).sum() / shares[has_trade].sum()
        )


class FixedQuantileBaseline:
    """固定分位策略。

    對每個交易日 t，回看窗口內有成交的費率，取指定分位點（預設 0.5）作為
    推薦利率。
    """

    def __init__(self, lookback_days: int = 60, quantile: float = 0.5) -> None:
        self.lookback_days = int(lookback_days)
        self.quantile = float(quantile)

    def recommend(
        self,
        df: pd.DataFrame,
        current_date: str,
        H: int,
        *,
        rate_col: str = "vwap_rate",
        shares_col: str = "total_shares",
    ) -> float:
        df_sorted = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        pos = int(df_sorted.index[df_sorted["trade_date"] == current_date][0])
        start = max(0, pos - self.lookback_days)
        window = df_sorted.iloc[start : pos + 1]

        rate = pd.to_numeric(window[rate_col], errors="coerce")
        shares = pd.to_numeric(window[shares_col], errors="coerce").fillna(0.0)
        has_trade = (shares > 0) & rate.notna()

        if has_trade.sum() == 0:
            hist_rate = pd.to_numeric(df_sorted[rate_col], errors="coerce")
            hist_shares = pd.to_numeric(df_sorted[shares_col], errors="coerce").fillna(0.0)
            hist_has = (hist_shares > 0) & hist_rate.notna()
            if hist_has.sum() == 0:
                return 20.0
            return float(
                (hist_rate[hist_has] * hist_shares[hist_has]).sum()
                / hist_shares[hist_has].sum()
            )

        return float(rate[has_trade].quantile(self.quantile))


def build_baseline_rates(
    df: pd.DataFrame,
    dates: list[str],
    H: int,
    *,
    naive_lookback: int = 60,
    quantile_lookback: int = 60,
    quantile: float = 0.5,
) -> dict[str, dict[str, float]]:
    """為每個交易日建構兩組基線利率。

    回傳 {date: {"naive": r, "quantile": r}}。
    """
    naive = HistoricalMeanBaseline(lookback_days=naive_lookback)
    quant = FixedQuantileBaseline(lookback_days=quantile_lookback, quantile=quantile)

    out: dict[str, dict[str, float]] = {}
    for d in dates:
        out[str(d)] = {
            "naive": float(naive.recommend(df, str(d), H)),
            "quantile": float(quant.recommend(df, str(d), H)),
        }
    return out


__all__ = [
    "HistoricalMeanBaseline",
    "FixedQuantileBaseline",
    "BaselineRate",
    "build_baseline_rates",
    "StrategyName",
]
