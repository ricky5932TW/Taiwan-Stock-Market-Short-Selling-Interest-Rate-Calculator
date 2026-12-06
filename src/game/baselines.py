"""兩組基線策略 (Baselines) — GAME-03 回測.

1. 歷史均價策略 (naive): 以個股歷史回看窗口內的加權平均費率作為推薦利率。
2. 固定分位策略 (quantile): 以個股固定分位點（預設 50%）的歷史費率作為推薦利率。

兩組基線皆支援 H ∈ {1, 3, 5, 20}，按 symbol 嚴格分組且僅使用 ≤ t 的歷史資訊
（Zero-Leakage，絕不存取 trade_date > current_date 的任何未來資料）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


StrategyName = Literal["naive", "quantile"]
FALLBACK_RATE_PCT: float = 20.0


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


def _causal_past_and_window(
    df: pd.DataFrame,
    current_date: str,
    lookback_days: int,
    *,
    symbol: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (past_df, window_df) strictly filtered to trade_date <= current_date.

    If ``symbol`` is provided (and ``symbol`` column exists in ``df``), filters
    to that symbol first so cross-symbol rows never mix.
    """
    sub = df
    if symbol is not None and "symbol" in sub.columns:
        sub = sub[sub["symbol"] == symbol]

    past = sub[sub["trade_date"] <= str(current_date)]
    if past.empty:
        return past, past

    past_sorted = past.sort_values("trade_date", kind="mergesort")
    if symbol is not None or "symbol" not in past_sorted.columns:
        window = past_sorted.iloc[-int(lookback_days) :]
    else:
        # Multi-symbol DataFrame without explicit symbol filter: slice by last
        # `lookback_days` unique trading dates <= current_date.
        unique_dates = past_sorted["trade_date"].drop_duplicates().iloc[-int(lookback_days) :]
        window = past_sorted[past_sorted["trade_date"].isin(unique_dates)]
    return past_sorted, window


def _weighted_mean_rate(
    df_slice: pd.DataFrame, rate_col: str, shares_col: str
) -> float | None:
    if df_slice.empty:
        return None
    rate = pd.to_numeric(df_slice[rate_col], errors="coerce")
    shares = pd.to_numeric(df_slice[shares_col], errors="coerce").fillna(0.0)
    has_trade = (shares > 0) & rate.notna()
    if int(has_trade.sum()) == 0:
        return None
    return float(
        (rate[has_trade] * shares[has_trade]).sum() / shares[has_trade].sum()
    )


class HistoricalMeanBaseline:
    """歷史均價策略（嚴格因果、個股隔離）。

    對每個交易日 t，回看該個股最近 lookback_days 個交易日（≤ t）內有成交的 SBL 日，
    取其股數加權平均費率作為推薦利率。若窗口內無成交，僅退回該個股「≤ t」的
    歷史均值（絕不觸碰未來資料），若全無歷史成交則退回上限 20%。
    """

    def __init__(self, lookback_days: int = 60) -> None:
        self.lookback_days = int(lookback_days)

    def recommend(
        self,
        df: pd.DataFrame,
        current_date: str,
        H: int,
        *,
        symbol: str | None = None,
        rate_col: str = "vwap_rate",
        shares_col: str = "total_shares",
    ) -> float:
        """回傳 current_date 之前（含當日）lookback_days 內的歷史加權平均費率。"""
        _ = H
        past, window = _causal_past_and_window(
            df, current_date, self.lookback_days, symbol=symbol
        )
        if past.empty:
            return FALLBACK_RATE_PCT

        val = _weighted_mean_rate(window, rate_col, shares_col)
        if val is not None:
            return val

        # Causal fallback: strictly trade_date <= current_date only.
        hist_val = _weighted_mean_rate(past, rate_col, shares_col)
        return hist_val if hist_val is not None else FALLBACK_RATE_PCT


class FixedQuantileBaseline:
    """固定分位策略（嚴格因果、個股隔離）。

    對每個交易日 t，回看該個股最近 lookback_days 個交易日（≤ t）內有成交的費率，
    取指定分位點（預設 0.5）作為推薦利率。缺失日期自動回退至 ≤ t 歷史資料，
    不會拋出 IndexError，亦絕不觸碰未來資料。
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
        symbol: str | None = None,
        rate_col: str = "vwap_rate",
        shares_col: str = "total_shares",
    ) -> float:
        _ = H
        past, window = _causal_past_and_window(
            df, current_date, self.lookback_days, symbol=symbol
        )
        if past.empty:
            return FALLBACK_RATE_PCT

        rate = pd.to_numeric(window[rate_col], errors="coerce")
        shares = pd.to_numeric(window[shares_col], errors="coerce").fillna(0.0)
        has_trade = (shares > 0) & rate.notna()

        if int(has_trade.sum()) > 0:
            return float(rate[has_trade].quantile(self.quantile))

        # Causal fallback: strictly trade_date <= current_date only.
        past_rate = pd.to_numeric(past[rate_col], errors="coerce")
        past_shares = pd.to_numeric(past[shares_col], errors="coerce").fillna(0.0)
        past_has = (past_shares > 0) & past_rate.notna()
        if int(past_has.sum()) > 0:
            return float(past_rate[past_has].quantile(self.quantile))
        return FALLBACK_RATE_PCT


def build_baseline_rates(
    df: pd.DataFrame,
    dates: list[str],
    H: int,
    *,
    symbol: str | None = None,
    naive_lookback: int = 60,
    quantile_lookback: int = 60,
    quantile: float = 0.5,
) -> dict[str, dict[str, float]]:
    """為單一標的（或未分組資料）的每個交易日建構兩組因果基線利率。

    回傳 {date: {"naive": r, "quantile": r}}。
    """
    naive = HistoricalMeanBaseline(lookback_days=naive_lookback)
    quant = FixedQuantileBaseline(lookback_days=quantile_lookback, quantile=quantile)

    sub = df[df["symbol"] == symbol] if (symbol is not None and "symbol" in df.columns) else df
    out: dict[str, dict[str, float]] = {}
    for d in dates:
        ds = str(d)
        out[ds] = {
            "naive": float(naive.recommend(sub, ds, H, symbol=symbol)),
            "quantile": float(quant.recommend(sub, ds, H, symbol=symbol)),
        }
    return out


def build_panel_baseline_rates(
    df: pd.DataFrame,
    dates: list[str],
    H: int,
    *,
    naive_lookback: int = 60,
    quantile_lookback: int = 60,
    quantile: float = 0.5,
    rate_col: str = "vwap_rate",
    shares_col: str = "total_shares",
) -> dict[tuple[str, str], dict[str, float]]:
    """高效按 symbol 分組計算全市場面板因果基線利率。

    回傳 {(symbol, trade_date): {"naive": r, "quantile": r}}，嚴格僅用該 symbol
    於 trade_date <= d 的歷史資料。
    """
    _ = H
    date_set = {str(d) for d in dates}
    out: dict[tuple[str, str], dict[str, float]] = {}

    if "symbol" in df.columns:
        groups = df.groupby("symbol", sort=False)
    else:
        groups = [("__DEFAULT__", df)]

    for sym, grp in groups:
        sym_str = str(sym)
        g = grp.sort_values("trade_date", kind="mergesort")
        g_dates = g["trade_date"].astype(str).to_numpy()
        g_rates = pd.to_numeric(g[rate_col], errors="coerce").to_numpy(dtype=float)
        g_shares = (
            pd.to_numeric(g[shares_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        valid = (g_shares > 0.0) & np.isfinite(g_rates)

        for i, d_str in enumerate(g_dates):
            if d_str not in date_set:
                continue

            # --- Naive (weighted mean) ---
            n_start = max(0, i + 1 - naive_lookback)
            w_valid = valid[n_start : i + 1]
            if w_valid.any():
                r_w = g_rates[n_start : i + 1][w_valid]
                s_w = g_shares[n_start : i + 1][w_valid]
                r_naive = float(np.dot(r_w, s_w) / s_w.sum())
            else:
                p_valid = valid[: i + 1]
                if p_valid.any():
                    r_p = g_rates[: i + 1][p_valid]
                    s_p = g_shares[: i + 1][p_valid]
                    r_naive = float(np.dot(r_p, s_p) / s_p.sum())
                else:
                    r_naive = FALLBACK_RATE_PCT

            # --- Quantile ---
            q_start = max(0, i + 1 - quantile_lookback)
            qw_valid = valid[q_start : i + 1]
            if qw_valid.any():
                r_quant = float(np.quantile(g_rates[q_start : i + 1][qw_valid], quantile))
            else:
                p_valid = valid[: i + 1]
                if p_valid.any():
                    r_quant = float(np.quantile(g_rates[: i + 1][p_valid], quantile))
                else:
                    r_quant = FALLBACK_RATE_PCT

            out[(sym_str, d_str)] = {"naive": r_naive, "quantile": r_quant}

    return out


__all__ = [
    "HistoricalMeanBaseline",
    "FixedQuantileBaseline",
    "BaselineRate",
    "build_baseline_rates",
    "build_panel_baseline_rates",
    "StrategyName",
]
