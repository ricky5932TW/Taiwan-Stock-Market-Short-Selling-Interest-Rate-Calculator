"""Multi-horizon right-censored SBL target generator (D-04, D-05, D-07)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbl_calc.config import HORIZONS


def _safe_numeric_array(df: pd.DataFrame, col: str, *, fill_value: float | None = None) -> np.ndarray:
    if col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce").astype(float)
    else:
        series = pd.Series(np.nan, index=df.index, dtype=float)
    if fill_value is not None:
        series = series.fillna(fill_value)
    return series.to_numpy(dtype=float)


def list_target_columns(horizons: tuple[int, ...] = HORIZONS) -> list[str]:
    """Return the canonical ordered list of multi-horizon target column names (D-04)."""
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("horizons must contain positive integers")
    cols: list[str] = []
    for h in horizons:
        cols.extend(
            [
                f"target_max_rate_{h}",
                f"target_vwap_rate_{h}",
                f"target_has_fill_{h}",
                f"target_total_shares_{h}",
            ]
        )
    return cols


def _attach_symbol_horizon_targets(
    symbol_df: pd.DataFrame,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    """Compute strictly future (t+1 .. t+H) targets for a single sorted symbol frame."""
    df = symbol_df.copy()
    if "trade_date" in df.columns:
        df = df.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    n = len(df)
    max_rates = _safe_numeric_array(df, "max_rate")
    vwap_rates = _safe_numeric_array(df, "vwap_rate")
    shares = _safe_numeric_array(df, "total_shares", fill_value=0.0)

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
                # D-05: right-censored zero-fill horizons MUST keep rate targets as NaN.

        target_cols[f"target_max_rate_{h}"] = t_max
        target_cols[f"target_vwap_rate_{h}"] = t_vwap
        target_cols[f"target_has_fill_{h}"] = t_has_fill
        target_cols[f"target_total_shares_{h}"] = t_shares

    target_frame = pd.DataFrame(target_cols, index=df.index)
    keep_cols = [c for c in df.columns if c not in target_frame.columns]
    return pd.concat([df[keep_cols], target_frame], axis=1)


def attach_horizon_targets(
    panel_df: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Attach per-symbol strictly future (t+1 .. t+H) SBL targets (D-04, D-05).

    Enforces:
    - Observed full horizon with >= 1 SBL fill: target_has_fill_H = 1.0,
      target_total_shares_H > 0, exact period max_rate and share-weighted VWAP.
    - Observed full horizon with 0 SBL fills: target_has_fill_H = 0.0,
      target_total_shares_H = 0.0, and NaN for target_max_rate_H / target_vwap_rate_H.
    - Tail rows lacking H future trading days for that symbol: all four targets NaN.
    """
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("horizons must contain positive integers")

    target_names = list_target_columns(horizons)
    if panel_df.empty:
        out = panel_df.copy()
        for col in target_names:
            out[col] = pd.Series(dtype=float)
        return out

    if "symbol" not in panel_df.columns:
        return _attach_symbol_horizon_targets(panel_df, horizons)

    sort_cols = ["symbol", "trade_date"] if "trade_date" in panel_df.columns else ["symbol"]
    sorted_panel = panel_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    groups: list[pd.DataFrame] = [
        _attach_symbol_horizon_targets(grp, horizons)
        for _, grp in sorted_panel.groupby("symbol", sort=True, dropna=False)
    ]
    return pd.concat(groups, ignore_index=True)
