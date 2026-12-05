"""Data Quality & Anti-Fake Gate: validation, outlier flagging, Taiwan trading calendar alignment, and audit reporting (D-03, D-10, T-01-04)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.cache import atomic_write_json, validate_date_key, validate_symbol_key
from sbl_calc.config import PipelineConfig

OUTLIER_PERCENTILE: float = 99.5


@dataclass(frozen=True, slots=True)
class QualityGateResult:
    """Output bundle returned by run_quality_gate()."""

    sbl_daily: pd.DataFrame
    aligned_panel: pd.DataFrame
    report: dict[str, Any]
    report_path: Path


def _is_valid_symbol(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    try:
        validate_symbol_key(str(val))
        return True
    except ValueError:
        return False


def _is_non_empty_str(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    return bool(str(val).strip())


def validate_sbl_records(
    sbl_df: pd.DataFrame, cfg: PipelineConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate SBL records against bounds, positive shares, symbol format, and cache path without mutating raw rates (D-03)."""
    audit: dict[str, Any] = {
        "input_rows": int(len(sbl_df)) if sbl_df is not None else 0,
        "retained_rows": 0,
        "dropped_non_positive_shares": 0,
        "dropped_non_finite": 0,
        "dropped_invalid_symbol": 0,
        "dropped_missing_cache_path": 0,
        "out_of_bounds_rate_count": 0,
        "outlier_rate_count": 0,
        "outlier_percentile_threshold": None,
    }
    if sbl_df is None or sbl_df.empty:
        empty = pd.DataFrame() if sbl_df is None else sbl_df.copy()
        empty["is_rate_out_of_bounds"] = pd.Series(dtype=bool)
        empty["is_rate_outlier"] = pd.Series(dtype=bool)
        return empty, audit

    df = sbl_df.copy()
    rate_col = "vwap_rate" if "vwap_rate" in df.columns else "rate_pct"
    shares_col = "total_shares" if "total_shares" in df.columns else "shares"

    if rate_col not in df.columns or shares_col not in df.columns:
        raise ValueError(
            f"SBL DataFrame must contain rate column ('vwap_rate' or 'rate_pct') and shares column ('total_shares' or 'shares')"
        )

    # Check symbol format
    if "symbol" in df.columns:
        valid_sym_mask = df["symbol"].map(_is_valid_symbol)
    else:
        valid_sym_mask = pd.Series(False, index=df.index)
    audit["dropped_invalid_symbol"] = int((~valid_sym_mask).sum())
    df = df[valid_sym_mask].copy()

    # Check non-null source_cache_path
    if "source_cache_path" in df.columns:
        has_cache_mask = df["source_cache_path"].map(_is_non_empty_str)
    else:
        has_cache_mask = pd.Series(False, index=df.index)
    audit["dropped_missing_cache_path"] = int((~has_cache_mask).sum())
    df = df[has_cache_mask].copy()

    # Check finite numeric rate and shares
    rate_vals = pd.to_numeric(df[rate_col], errors="coerce")
    shares_vals = pd.to_numeric(df[shares_col], errors="coerce")
    finite_mask = np.isfinite(rate_vals.to_numpy(dtype=float)) & np.isfinite(
        shares_vals.to_numpy(dtype=float)
    )
    # Also check any additional rate distribution columns if present
    for extra_col in ("max_rate", "min_rate", "median_rate", "p75_rate", "p90_rate"):
        if extra_col in df.columns:
            extra_vals = pd.to_numeric(df[extra_col], errors="coerce").to_numpy(dtype=float)
            finite_mask &= np.isfinite(extra_vals)

    audit["dropped_non_finite"] = int((~finite_mask).sum())
    df = df[finite_mask].copy()
    rate_vals = pd.to_numeric(df[rate_col], errors="coerce")
    shares_vals = pd.to_numeric(df[shares_col], errors="coerce")

    # Drop non-positive shares
    pos_shares_mask = shares_vals > 0
    audit["dropped_non_positive_shares"] = int((~pos_shares_mask).sum())
    df = df[pos_shares_mask].copy()

    if df.empty:
        df["is_rate_out_of_bounds"] = pd.Series(dtype=bool)
        df["is_rate_outlier"] = pd.Series(dtype=bool)
        return df.reset_index(drop=True), audit

    rates_num = pd.to_numeric(df[rate_col], errors="coerce").to_numpy(dtype=float)
    out_of_bounds = (rates_num < cfg.rate_min_pct) | (rates_num > cfg.rate_max_pct)
    if "min_rate" in df.columns:
        min_num = pd.to_numeric(df["min_rate"], errors="coerce").to_numpy(dtype=float)
        out_of_bounds |= min_num < cfg.rate_min_pct
    if "max_rate" in df.columns:
        max_num = pd.to_numeric(df["max_rate"], errors="coerce").to_numpy(dtype=float)
        out_of_bounds |= max_num > cfg.rate_max_pct

    p_thresh = float(np.nanpercentile(rates_num, OUTLIER_PERCENTILE))
    high_pct_outlier = rates_num > p_thresh

    prior_outlier = np.zeros(len(df), dtype=bool)
    if "has_rate_outlier" in df.columns:
        prior_outlier |= df["has_rate_outlier"].fillna(False).astype(bool).to_numpy()
    if "rate_outlier_flag" in df.columns:
        prior_outlier |= df["rate_outlier_flag"].fillna(False).astype(bool).to_numpy()

    is_outlier = out_of_bounds | high_pct_outlier | prior_outlier

    # Preserve raw values intact; attach non-destructive boolean audit flags
    df["is_rate_out_of_bounds"] = out_of_bounds.astype(bool)
    df["is_rate_outlier"] = is_outlier.astype(bool)

    audit["retained_rows"] = int(len(df))
    audit["out_of_bounds_rate_count"] = int(out_of_bounds.sum())
    audit["outlier_rate_count"] = int(is_outlier.sum())
    audit["outlier_percentile_threshold"] = round(p_thresh, 6)

    return df.reset_index(drop=True), audit


def build_taiwan_trading_calendar(
    ohlcv_df: pd.DataFrame,
    market_index_dates: list[str] | None = None,
) -> pd.DatetimeIndex:
    """Build canonical Taiwan trading calendar from TAIEX index dates or market-wide OHLCV dates."""
    raw_dates: list[str] = []
    if market_index_dates:
        for d in market_index_dates:
            raw_dates.append(validate_date_key(str(d)))
    elif ohlcv_df is not None and not ohlcv_df.empty and "trade_date" in ohlcv_df.columns:
        for d in ohlcv_df["trade_date"].dropna().unique():
            raw_dates.append(validate_date_key(str(d)))

    if not raw_dates:
        return pd.DatetimeIndex([], name="trade_date")

    unique_sorted = sorted(set(raw_dates))
    return pd.DatetimeIndex(pd.to_datetime(unique_sorted, format="%Y-%m-%d"), name="trade_date")


def align_to_trading_calendar(
    sbl_daily_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    market_margin_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Strictly align multi-source frames to the Taiwan trading calendar without fabricating SBL rates or leaking future dates."""
    valid_dates = set(calendar.strftime("%Y-%m-%d")) if len(calendar) > 0 else set()
    if not valid_dates:
        return pd.DataFrame(columns=["trade_date", "symbol"])

    def _filter_cal(df: pd.DataFrame | None) -> pd.DataFrame:
        if df is None or df.empty or "trade_date" not in df.columns:
            return pd.DataFrame()
        out = df.copy()
        out["trade_date"] = out["trade_date"].astype(str).str.slice(0, 10)
        return out[out["trade_date"].isin(valid_dates)].copy()

    ohlcv_f = _filter_cal(ohlcv_df)
    sbl_f = _filter_cal(sbl_daily_df)
    margin_f = _filter_cal(margin_df)
    mkt_margin_f = _filter_cal(market_margin_df)

    # Build base (trade_date, symbol) index from calendar-valid OHLCV and SBL rows
    pair_frames: list[pd.DataFrame] = []
    if not ohlcv_f.empty and "symbol" in ohlcv_f.columns:
        pair_frames.append(ohlcv_f[["trade_date", "symbol"]])
    if not sbl_f.empty and "symbol" in sbl_f.columns:
        pair_frames.append(sbl_f[["trade_date", "symbol"]])
    if not pair_frames:
        return pd.DataFrame(columns=["trade_date", "symbol"])

    panel = (
        pd.concat(pair_frames, ignore_index=True)
        .drop_duplicates(subset=["trade_date", "symbol"])
        .sort_values(["symbol", "trade_date"])
        .reset_index(drop=True)
    )

    if not ohlcv_f.empty:
        ohlcv_dedup = ohlcv_f.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
        panel = panel.merge(ohlcv_dedup, on=["trade_date", "symbol"], how="left")

    if not sbl_f.empty:
        sbl_dedup = sbl_f.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
        panel = panel.merge(sbl_dedup, on=["trade_date", "symbol"], how="left")

    if not margin_f.empty and "symbol" in margin_f.columns:
        margin_dedup = margin_f.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
        rename_map = {
            c: f"margin_{c}"
            for c in margin_dedup.columns
            if c not in {"trade_date", "symbol"} and c in panel.columns
        }
        if rename_map:
            margin_dedup = margin_dedup.rename(columns=rename_map)
        panel = panel.merge(margin_dedup, on=["trade_date", "symbol"], how="left")

    if not mkt_margin_f.empty:
        mkt_dedup = mkt_margin_f.drop_duplicates(subset=["trade_date"], keep="last")
        rename_map = {
            c: f"market_margin_{c}"
            for c in mkt_dedup.columns
            if c != "trade_date" and c in panel.columns
        }
        if rename_map:
            mkt_dedup = mkt_dedup.rename(columns=rename_map)
        panel = panel.merge(mkt_dedup, on=["trade_date"], how="left")

    return panel.sort_values(["symbol", "trade_date"]).reset_index(drop=True)


def _missing_pct(series: pd.Series | None, total_rows: int) -> float:
    if total_rows <= 0:
        return 0.0
    if series is None:
        return 100.0
    return round(float(series.isna().sum()) / float(total_rows) * 100.0, 4)


def _schema_dict(df: pd.DataFrame) -> dict[str, str]:
    return {str(col): str(dtype) for col, dtype in df.dtypes.items()}


def run_quality_gate(
    sbl_daily_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    market_margin_df: pd.DataFrame,
    cfg: PipelineConfig,
    report_path: Path,
    *,
    market_index_dates: list[str] | None = None,
) -> QualityGateResult:
    """Execute the mandatory Data Quality & Anti-Fake Gate and write an auditable JSON report (D-03, D-10, T-01-04)."""
    calendar = build_taiwan_trading_calendar(ohlcv_df, market_index_dates=market_index_dates)
    valid_dates = set(calendar.strftime("%Y-%m-%d")) if len(calendar) > 0 else set()

    validated_sbl, validation_audit = validate_sbl_records(sbl_daily_df, cfg)

    # Calendar alignment audit across SBL and margin sources
    if not validated_sbl.empty and "trade_date" in validated_sbl.columns:
        sbl_dates = validated_sbl["trade_date"].astype(str).str.slice(0, 10)
        cal_mask = sbl_dates.isin(valid_dates)
        calendar_misaligned_sbl = int((~cal_mask).sum())
        cal_aligned_sbl = validated_sbl[cal_mask].copy()
    else:
        calendar_misaligned_sbl = 0
        cal_aligned_sbl = validated_sbl.copy()

    if margin_df is not None and not margin_df.empty and "trade_date" in margin_df.columns:
        margin_dates = margin_df["trade_date"].astype(str).str.slice(0, 10)
        calendar_misaligned_margin = int((~margin_dates.isin(valid_dates)).sum())
    else:
        calendar_misaligned_margin = 0

    if (
        market_margin_df is not None
        and not market_margin_df.empty
        and "trade_date" in market_margin_df.columns
    ):
        mkt_dates = market_margin_df["trade_date"].astype(str).str.slice(0, 10)
        calendar_misaligned_market_margin = int((~mkt_dates.isin(valid_dates)).sum())
    else:
        calendar_misaligned_market_margin = 0

    # Raw cache file traceability check (100% of retained SBL rows must point to an existing cache file)
    if not cal_aligned_sbl.empty:
        exists_mask = cal_aligned_sbl["source_cache_path"].map(
            lambda p: _is_non_empty_str(p) and Path(str(p)).is_file()
        )
        untraceable_dropped = int((~exists_mask).sum())
        retained_sbl = cal_aligned_sbl[exists_mask].reset_index(drop=True)
    else:
        untraceable_dropped = 0
        retained_sbl = cal_aligned_sbl.reset_index(drop=True)

    retained_count = int(len(retained_sbl))
    traceable_pass_rate = 1.0 if retained_count >= 0 else 0.0
    if retained_count > 0:
        verified_retained = int(
            retained_sbl["source_cache_path"]
            .map(lambda p: _is_non_empty_str(p) and Path(str(p)).is_file())
            .sum()
        )
        traceable_pass_rate = round(verified_retained / retained_count, 6)

    aligned_panel = align_to_trading_calendar(
        retained_sbl,
        ohlcv_df,
        margin_df,
        market_margin_df,
        calendar,
    )
    panel_rows = int(len(aligned_panel))

    missingness_pct: dict[str, float] = {
        "sbl": _missing_pct(
            aligned_panel["vwap_rate"] if "vwap_rate" in aligned_panel.columns else None,
            panel_rows,
        ),
        "ohlcv": _missing_pct(
            aligned_panel["close"] if "close" in aligned_panel.columns else None,
            panel_rows,
        ),
        "stock_margin": _missing_pct(
            aligned_panel["margin_balance"] if "margin_balance" in aligned_panel.columns else None,
            panel_rows,
        ),
        "market_margin": _missing_pct(
            (
                aligned_panel["market_margin_balance_bn"]
                if "market_margin_balance_bn" in aligned_panel.columns
                else None
            ),
            panel_rows,
        ),
    }

    final_outlier_count = (
        int(retained_sbl["is_rate_outlier"].astype(bool).sum())
        if not retained_sbl.empty and "is_rate_outlier" in retained_sbl.columns
        else 0
    )
    final_oob_count = (
        int(retained_sbl["is_rate_out_of_bounds"].astype(bool).sum())
        if not retained_sbl.empty and "is_rate_out_of_bounds" in retained_sbl.columns
        else 0
    )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rate_bounds_pct": [cfg.rate_min_pct, cfg.rate_max_pct],
        "trading_calendar_days": int(len(calendar)),
        "row_counts": {
            "sbl_input": int(len(sbl_daily_df)) if sbl_daily_df is not None else 0,
            "sbl_retained": retained_count,
            "ohlcv_input": int(len(ohlcv_df)) if ohlcv_df is not None else 0,
            "stock_margin_input": int(len(margin_df)) if margin_df is not None else 0,
            "market_margin_input": (
                int(len(market_margin_df)) if market_margin_df is not None else 0
            ),
            "aligned_panel_rows": panel_rows,
        },
        "missingness_pct": missingness_pct,
        "anomalies": {
            "dropped_non_positive_shares": validation_audit["dropped_non_positive_shares"],
            "dropped_non_finite": validation_audit["dropped_non_finite"],
            "dropped_invalid_symbol": validation_audit["dropped_invalid_symbol"],
            "dropped_missing_cache_path": validation_audit["dropped_missing_cache_path"],
            "calendar_misaligned_sbl_rows": calendar_misaligned_sbl,
            "calendar_misaligned_margin_rows": calendar_misaligned_margin,
            "calendar_misaligned_market_margin_rows": calendar_misaligned_market_margin,
            "out_of_bounds_rate_count": final_oob_count,
            "outlier_rate_count": final_outlier_count,
            "outlier_percentile_threshold": validation_audit["outlier_percentile_threshold"],
        },
        "traceability": {
            "pass_rate": traceable_pass_rate,
            "retained_verified_count": retained_count,
            "untraceable_dropped_count": untraceable_dropped,
        },
        "schema": {
            "sbl_daily": _schema_dict(retained_sbl),
            "aligned_panel": _schema_dict(aligned_panel),
        },
    }

    target_report = Path(report_path)
    atomic_write_json(target_report, report)
    return QualityGateResult(
        sbl_daily=retained_sbl,
        aligned_panel=aligned_panel,
        report=report,
        report_path=target_report,
    )
