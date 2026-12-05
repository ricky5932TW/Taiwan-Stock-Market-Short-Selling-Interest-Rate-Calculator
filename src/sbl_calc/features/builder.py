"""Zero-leakage feature engineering and multi-horizon target builder (D-04, D-05, D-07, D-08, T-01-03)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS

TRADING_DAYS_PER_YEAR: float = 252.0
_PARKINSON_DENOM: float = 4.0 * math.log(2.0)


def _compute_days_since_last_trade(has_trade: np.ndarray) -> np.ndarray:
    """Compute trading days elapsed since the most recent SBL trade (strictly <= t)."""
    n = len(has_trade)
    out = np.full(n, np.nan, dtype=float)
    last_trade_idx: int | None = None
    for i in range(n):
        if bool(has_trade[i]):
            last_trade_idx = i
            out[i] = 0.0
        elif last_trade_idx is not None:
            out[i] = float(i - last_trade_idx)
    return out


def _safe_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").astype(float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def build_symbol_features(
    aligned_df: pd.DataFrame,
    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS,
) -> pd.DataFrame:
    """Build strictly causal (<= t) SBL, price/volatility, and margin features.

    Pure function shared by Phase 1 batch research and Phase 5 live inference
    to prevent training-serving skew. Never uses future rows (no negative shifts,
    no backfill, and no global dataset scaling/imputation statistics).
    """
    if not lookback_windows or any(w <= 0 for w in lookback_windows):
        raise ValueError("lookback_windows must contain positive integers")

    base_cols = [c for c in aligned_df.columns if not str(c).startswith("target_")]
    df = aligned_df[base_cols].copy()
    if "trade_date" in df.columns:
        df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if df.empty:
        return df

    vwap_rate = _safe_numeric_series(df, "vwap_rate")
    max_rate = _safe_numeric_series(df, "max_rate")
    total_shares = _safe_numeric_series(df, "total_shares").fillna(0.0)
    trade_count = _safe_numeric_series(df, "trade_count").fillna(0.0)
    has_trade_series = (trade_count > 0) | ((total_shares > 0) & vwap_rate.notna())

    open_px = _safe_numeric_series(df, "open")
    high_px = _safe_numeric_series(df, "high")
    low_px = _safe_numeric_series(df, "low")
    close_px = _safe_numeric_series(df, "close")
    volume = _safe_numeric_series(df, "volume")
    margin_balance = _safe_numeric_series(df, "margin_balance")
    market_margin = _safe_numeric_series(df, "market_margin_balance_bn")

    new_cols: dict[str, pd.Series | np.ndarray] = {}

    # SBL causal state (forward-fill only, never backfill, paired with recency counter)
    new_cols["sbl_has_trade"] = has_trade_series.astype(np.int8)
    new_cols["last_valid_vwap_rate"] = vwap_rate.ffill()
    new_cols["last_valid_max_rate"] = max_rate.ffill()
    new_cols["days_since_last_trade"] = _compute_days_since_last_trade(
        has_trade_series.to_numpy(dtype=bool)
    )

    # Price / volatility base terms (strictly <= t)
    prev_close = close_px.shift(1)
    valid_ratio = (close_px > 0) & (prev_close > 0)
    log_ret_1d = pd.Series(np.nan, index=df.index, dtype=float)
    log_ret_1d.loc[valid_ratio] = np.log(
        close_px.loc[valid_ratio] / prev_close.loc[valid_ratio]
    )
    new_cols["log_return_1d"] = log_ret_1d

    valid_hl = (high_px > 0) & (low_px > 0) & (high_px >= low_px)
    hl_log_sq = pd.Series(np.nan, index=df.index, dtype=float)
    hl_log_sq.loc[valid_hl] = np.square(
        np.log(high_px.loc[valid_hl] / low_px.loc[valid_hl])
    )

    tr_hl = high_px - low_px
    tr_hc = (high_px - prev_close).abs()
    tr_lc = (low_px - prev_close).abs()
    true_range = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1, skipna=True)
    tr_pct = true_range / close_px.where(close_px > 0)
    new_cols["true_range_pct"] = tr_pct

    # Margin ratio (FinMind stock margin is in lots=1000 shares; Yahoo volume is in shares)
    new_cols["margin_to_vol_ratio"] = (margin_balance * 1000.0) / volume.where(
        volume > 0
    )

    active_float = has_trade_series.astype(float)
    ann_factor = math.sqrt(TRADING_DAYS_PER_YEAR)

    for w in lookback_windows:
        # SBL multi-window features (no fake 0-fill on rate stats)
        new_cols[f"sbl_active_ratio_{w}d"] = active_float.rolling(
            window=w, min_periods=1
        ).mean()
        new_cols[f"sbl_total_shares_{w}d"] = total_shares.rolling(
            window=w, min_periods=1
        ).sum()
        new_cols[f"sbl_vwap_mean_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).mean()
        new_cols[f"sbl_vwap_std_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=2
        ).std(ddof=1)
        new_cols[f"sbl_max_rate_{w}d"] = max_rate.rolling(
            window=w, min_periods=1
        ).max()
        new_cols[f"sbl_rate_p75_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).quantile(0.75)
        new_cols[f"sbl_rate_p90_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).quantile(0.90)

        # Price & volatility multi-window features
        lagged_close = close_px.shift(w)
        new_cols[f"return_{w}d"] = (close_px / lagged_close.where(lagged_close > 0)) - 1.0
        new_cols[f"realized_vol_{w}d"] = (
            log_ret_1d.rolling(window=w, min_periods=min(2, w)).std(ddof=1) * ann_factor
        )
        parkinson_var = (
            hl_log_sq.rolling(window=w, min_periods=1).mean() / _PARKINSON_DENOM
        )
        new_cols[f"parkinson_vol_{w}d"] = np.sqrt(parkinson_var.clip(lower=0.0)) * ann_factor
        new_cols[f"atr_pct_{w}d"] = tr_pct.rolling(window=w, min_periods=1).mean()

        # Margin multi-window changes (strictly <= t)
        lagged_margin = margin_balance.shift(w)
        new_cols[f"margin_chg_{w}d"] = (
            (margin_balance - lagged_margin) / lagged_margin.where(lagged_margin > 0)
        )
        lagged_mkt_margin = market_margin.shift(w)
        new_cols[f"market_margin_chg_{w}d"] = (
            (market_margin - lagged_mkt_margin)
            / lagged_mkt_margin.where(lagged_mkt_margin > 0)
        )

    features_frame = pd.DataFrame(new_cols, index=df.index)
    # Drop any pre-existing columns with the same names to keep output deterministic
    keep_cols = [c for c in df.columns if c not in features_frame.columns]
    return pd.concat([df[keep_cols], features_frame], axis=1)


def attach_horizon_targets(
    aligned_df: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Attach future (t+1 .. t+H) SBL targets while preserving NaN on zero-fill horizons.

    Enforces D-04 and D-05:
    - Observed full horizon with >= 1 SBL fill: target_has_fill_H = 1, positive
      target_total_shares_H, and exact period max / share-weighted VWAP rate.
    - Observed full horizon with 0 SBL fills: target_has_fill_H = 0,
      target_total_shares_H = 0, and target_max_rate_H / target_vwap_rate_H = NaN.
    - Tail rows without H future trading days available: all four target columns = NaN.
    """
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("horizons must contain positive integers")

    df = aligned_df.copy()
    if "trade_date" in df.columns:
        df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    n = len(df)
    max_rates = _safe_numeric_series(df, "max_rate").to_numpy(dtype=float)
    vwap_rates = _safe_numeric_series(df, "vwap_rate").to_numpy(dtype=float)
    shares = _safe_numeric_series(df, "total_shares").fillna(0.0).to_numpy(dtype=float)

    target_cols: dict[str, np.ndarray] = {}
    for h in horizons:
        t_max = np.full(n, np.nan, dtype=float)
        t_vwap = np.full(n, np.nan, dtype=float)
        t_has_fill = np.full(n, np.nan, dtype=float)
        t_shares = np.full(n, np.nan, dtype=float)

        for i in range(n):
            if i + h >= n:
                continue
            sl = slice(i + 1, i + 1 + h)
            sh_win = shares[sl]
            vr_win = vwap_rates[sl]
            mr_win = max_rates[sl]

            valid_fill = (sh_win > 0.0) & np.isfinite(vr_win)
            if np.any(valid_fill):
                valid_shares = sh_win[valid_fill]
                total_sh = float(np.sum(valid_shares))
                t_has_fill[i] = 1.0
                t_shares[i] = total_sh
                valid_max = mr_win[valid_fill & np.isfinite(mr_win)]
                t_max[i] = (
                    float(np.max(valid_max))
                    if valid_max.size > 0
                    else float(np.max(vr_win[valid_fill]))
                )
                t_vwap[i] = float(
                    np.sum(vr_win[valid_fill] * valid_shares) / total_sh
                )
            else:
                t_has_fill[i] = 0.0
                t_shares[i] = 0.0
                # D-05: leave t_max[i] and t_vwap[i] as NaN (never 0.0 or carry-forward)

        target_cols[f"target_max_rate_{h}"] = t_max
        target_cols[f"target_vwap_rate_{h}"] = t_vwap
        target_cols[f"target_has_fill_{h}"] = t_has_fill
        target_cols[f"target_total_shares_{h}"] = t_shares

    target_frame = pd.DataFrame(target_cols, index=df.index)
    keep_cols = [c for c in df.columns if c not in target_frame.columns]
    return pd.concat([df[keep_cols], target_frame], axis=1)
