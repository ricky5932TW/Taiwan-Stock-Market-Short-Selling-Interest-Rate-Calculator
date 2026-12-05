"""Zero-leakage multi-window feature builder shared by batch research and live inference (D-07, D-08, T-01-03)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sbl_calc.config import LOOKBACK_WINDOWS
from sbl_calc.features.targets import attach_horizon_targets

TRADING_DAYS_PER_YEAR: float = 252.0
_PARKINSON_DENOM: float = 4.0 * math.log(2.0)

_BASE_FEATURE_COLUMNS: tuple[str, ...] = (
    "sbl_has_trade",
    "last_valid_vwap_rate",
    "last_valid_max_rate",
    "days_since_last_trade",
    "log_return_1d",
    "true_range_pct",
    "margin_to_vol_ratio",
)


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


def list_feature_columns(
    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS,
) -> list[str]:
    """Return the deterministic ordered list of causal feature column names (D-08)."""
    if not lookback_windows or any(w <= 0 for w in lookback_windows):
        raise ValueError("lookback_windows must contain positive integers")
    cols: list[str] = list(_BASE_FEATURE_COLUMNS)
    for w in lookback_windows:
        cols.extend(
            [
                f"sbl_active_ratio_{w}d",
                f"sbl_cum_shares_{w}d",
                f"sbl_vwap_mean_{w}d",
                f"sbl_vwap_std_{w}d",
                f"sbl_vwap_q50_{w}d",
                f"sbl_vwap_q75_{w}d",
                f"sbl_vwap_q90_{w}d",
                f"sbl_max_rate_{w}d",
                f"ret_log_{w}d",
                f"realized_vol_ann_{w}d",
                f"parkinson_vol_ann_{w}d",
                f"atr_pct_{w}d",
                f"volume_log_mean_{w}d",
                f"margin_bal_chg_{w}d",
                f"margin_to_vol_{w}d",
                f"market_margin_chg_{w}d",
            ]
        )
    return cols


def build_symbol_features(
    symbol_df: pd.DataFrame,
    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS,
) -> pd.DataFrame:
    """Build strictly causal (<= t) SBL, price/volatility, and margin features.

    Stateless pure function shared by Phase 1 batch research and Phase 5 single-symbol
    online inference to guarantee zero training-serving skew. Never uses future rows
    (no negative shifts, no backfill, and no cross-symbol or global dataset statistics).
    """
    feature_names = list_feature_columns(lookback_windows)

    base_cols = [c for c in symbol_df.columns if not str(c).startswith("target_")]
    df = symbol_df[base_cols].copy()
    if "trade_date" in df.columns:
        df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if df.empty:
        keep_cols = [c for c in df.columns if c not in feature_names]
        empty_feats = pd.DataFrame(
            {c: pd.Series(dtype=np.int8 if c == "sbl_has_trade" else float) for c in feature_names}
        )
        return pd.concat([df[keep_cols], empty_feats], axis=1)

    vwap_rate = _safe_numeric_series(df, "vwap_rate")
    max_rate = _safe_numeric_series(df, "max_rate")
    total_shares = _safe_numeric_series(df, "total_shares").fillna(0.0)
    trade_count = _safe_numeric_series(df, "trade_count").fillna(0.0)
    has_trade_series = (trade_count > 0) | ((total_shares > 0) & vwap_rate.notna())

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
    pos_close = close_px.where(close_px > 0)
    new_cols["true_range_pct"] = true_range / pos_close

    log_volume = np.log1p(volume.where(volume >= 0))

    # Margin ratio (FinMind stock margin is in lots=1000 shares; Yahoo volume is in shares)
    margin_to_vol_ratio = (margin_balance * 1000.0) / volume.where(volume > 0)
    new_cols["margin_to_vol_ratio"] = margin_to_vol_ratio

    active_float = has_trade_series.astype(float)
    ann_factor = math.sqrt(TRADING_DAYS_PER_YEAR)

    for w in lookback_windows:
        # SBL multi-window features (valid SBL days only; never synthetic 0-fill on rates)
        new_cols[f"sbl_active_ratio_{w}d"] = active_float.rolling(
            window=w, min_periods=1
        ).mean()
        new_cols[f"sbl_cum_shares_{w}d"] = total_shares.rolling(
            window=w, min_periods=1
        ).sum()
        new_cols[f"sbl_vwap_mean_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).mean()
        new_cols[f"sbl_vwap_std_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=2
        ).std(ddof=1)
        new_cols[f"sbl_vwap_q50_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).quantile(0.50)
        new_cols[f"sbl_vwap_q75_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).quantile(0.75)
        new_cols[f"sbl_vwap_q90_{w}d"] = vwap_rate.rolling(
            window=w, min_periods=1
        ).quantile(0.90)
        new_cols[f"sbl_max_rate_{w}d"] = max_rate.rolling(
            window=w, min_periods=1
        ).max()

        # Price & volatility multi-window features
        lagged_close = close_px.shift(w)
        valid_w = (close_px > 0) & (lagged_close > 0)
        ret_log_w = pd.Series(np.nan, index=df.index, dtype=float)
        ret_log_w.loc[valid_w] = np.log(close_px.loc[valid_w] / lagged_close.loc[valid_w])
        new_cols[f"ret_log_{w}d"] = ret_log_w

        new_cols[f"realized_vol_ann_{w}d"] = (
            log_ret_1d.rolling(window=w, min_periods=min(2, w)).std(ddof=1) * ann_factor
        )
        parkinson_var = (
            hl_log_sq.rolling(window=w, min_periods=1).mean() / _PARKINSON_DENOM
        )
        new_cols[f"parkinson_vol_ann_{w}d"] = (
            np.sqrt(parkinson_var.clip(lower=0.0)) * ann_factor
        )
        new_cols[f"atr_pct_{w}d"] = (
            true_range.rolling(window=w, min_periods=1).mean() / pos_close
        )
        new_cols[f"volume_log_mean_{w}d"] = log_volume.rolling(
            window=w, min_periods=1
        ).mean()

        # Margin multi-window features (strictly <= t)
        lagged_margin = margin_balance.shift(w)
        new_cols[f"margin_bal_chg_{w}d"] = (
            (margin_balance - lagged_margin) / lagged_margin.where(lagged_margin > 0)
        )
        new_cols[f"margin_to_vol_{w}d"] = margin_to_vol_ratio.rolling(
            window=w, min_periods=1
        ).mean()
        lagged_mkt_margin = market_margin.shift(w)
        new_cols[f"market_margin_chg_{w}d"] = (
            (market_margin - lagged_mkt_margin)
            / lagged_mkt_margin.where(lagged_mkt_margin > 0)
        )

    features_frame = pd.DataFrame(new_cols, index=df.index)[feature_names]
    keep_cols = [c for c in df.columns if c not in features_frame.columns]
    return pd.concat([df[keep_cols], features_frame], axis=1)


def build_panel_features(
    panel_df: pd.DataFrame,
    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS,
) -> pd.DataFrame:
    """Compute multi-window features per symbol by strictly delegating to build_symbol_features."""
    feature_names = list_feature_columns(lookback_windows)
    if panel_df.empty:
        return build_symbol_features(panel_df, lookback_windows=lookback_windows)

    if "symbol" not in panel_df.columns:
        return build_symbol_features(panel_df, lookback_windows=lookback_windows)

    sort_cols = ["symbol", "trade_date"] if "trade_date" in panel_df.columns else ["symbol"]
    sorted_panel = panel_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    groups: list[pd.DataFrame] = [
        build_symbol_features(grp.reset_index(drop=True), lookback_windows=lookback_windows)
        for _, grp in sorted_panel.groupby("symbol", sort=True, dropna=False)
    ]
    out = pd.concat(groups, ignore_index=True)
    # Ensure deterministic column order with feature_names present
    for col in feature_names:
        if col not in out.columns:
            out[col] = np.nan
    return out


__all__ = [
    "attach_horizon_targets",
    "build_panel_features",
    "build_symbol_features",
    "list_feature_columns",
]
