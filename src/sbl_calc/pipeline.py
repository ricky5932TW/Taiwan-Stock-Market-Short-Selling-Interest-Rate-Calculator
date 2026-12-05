"""End-to-end single-symbol tracer pipeline (fetch -> cache -> align -> features/targets -> embargoed split)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.cache import (
    atomic_write_json,
    atomic_write_parquet,
    safe_cache_path,
    validate_date_key,
    validate_symbol_key,
)
from sbl_calc.config import PipelineConfig
from sbl_calc.data.market_fetcher import (
    fetch_finmind_market_margin,
    fetch_finmind_stock_margin,
    fetch_yahoo_daily_bars,
)
from sbl_calc.data.sbl_fetcher import (
    DAILY_SBL_COLUMNS,
    aggregate_sbl_daily,
    fetch_sbl_day_twse,
)
from sbl_calc.features.builder import (
    attach_horizon_targets,
    build_symbol_features,
)


def _bare_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if cleaned.endswith(".TWO"):
        cleaned = cleaned[:-4]
    elif cleaned.endswith(".TW"):
        cleaned = cleaned[:-3]
    return validate_symbol_key(cleaned)


def compute_embargoed_split(
    trade_dates: list[str],
    *,
    embargo_days: int = 20,
    train_ratio: float = 0.6,
) -> dict[str, Any]:
    """Compute a 1-fold chronological split enforcing (val_start_idx - train_end_idx) > embargo_days (D-09)."""
    if embargo_days < 1:
        raise ValueError("embargo_days must be >= 1")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")

    n_rows = len(trade_dates)
    usable = n_rows - embargo_days
    if usable < 2:
        raise ValueError(
            f"Insufficient trading days ({n_rows}) for 1-fold split with embargo_days={embargo_days}"
        )

    train_count = max(1, min(usable - 1, int(usable * train_ratio)))
    train_end_idx = train_count - 1
    val_start_idx = train_end_idx + embargo_days + 1
    val_end_idx = n_rows - 1

    if (val_start_idx - train_end_idx) <= embargo_days or val_start_idx > val_end_idx:
        raise ValueError(
            f"Invalid embargoed split indices: train_end={train_end_idx}, "
            f"val_start={val_start_idx}, n_rows={n_rows}, embargo_days={embargo_days}"
        )

    return {
        "mode": "expanding",
        "embargo_days": int(embargo_days),
        "gap_trading_days": int(val_start_idx - train_end_idx - 1),
        "train_start_idx": 0,
        "train_end_idx": int(train_end_idx),
        "val_start_idx": int(val_start_idx),
        "val_end_idx": int(val_end_idx),
        "train_rows": int(train_end_idx + 1),
        "val_rows": int(val_end_idx - val_start_idx + 1),
        "train_start_date": trade_dates[0],
        "train_end_date": trade_dates[train_end_idx],
        "val_start_date": trade_dates[val_start_idx],
        "val_end_date": trade_dates[val_end_idx],
    }


def _align_symbol_sources(
    symbol: str,
    bars_df: pd.DataFrame,
    sbl_daily_df: pd.DataFrame,
    stock_margin_df: pd.DataFrame,
    market_margin_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-align SBL daily stats and margin series onto the symbol's OHLCV trading calendar."""
    calendar_df = (
        bars_df.sort_values("trade_date", kind="mergesort")
        .drop_duplicates(subset=["trade_date"], keep="last")
        .reset_index(drop=True)
    )
    calendar_df["symbol"] = symbol

    if sbl_daily_df.empty:
        sbl_frame = pd.DataFrame(columns=list(DAILY_SBL_COLUMNS))
    else:
        sbl_frame = sbl_daily_df.copy()

    aligned = calendar_df.merge(
        sbl_frame,
        on=["trade_date", "symbol"],
        how="left",
        validate="one_to_one",
    )

    # Preserve NaN for all SBL rate columns on zero-trade days (D-01, D-05).
    aligned["market"] = aligned["market"].fillna("TWSE")
    default_asset_type = "ETF" if symbol.startswith("00") else "stock"
    aligned["asset_type"] = aligned["asset_type"].fillna(default_asset_type)
    aligned["total_shares"] = (
        pd.to_numeric(aligned["total_shares"], errors="coerce")
        .fillna(0)
        .astype(np.int64)
    )
    aligned["trade_count"] = (
        pd.to_numeric(aligned["trade_count"], errors="coerce")
        .fillna(0)
        .astype(np.int64)
    )
    aligned["has_rate_outlier"] = (
        aligned["has_rate_outlier"].fillna(False).astype(bool)
    )

    if not stock_margin_df.empty:
        sm = stock_margin_df.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
        aligned = aligned.merge(
            sm,
            on=["trade_date", "symbol"],
            how="left",
            validate="one_to_one",
        )
    else:
        aligned["margin_balance"] = np.nan
        aligned["short_sale_balance"] = np.nan

    if not market_margin_df.empty:
        mm = market_margin_df.drop_duplicates(subset=["trade_date"], keep="last")
        aligned = aligned.merge(
            mm,
            on=["trade_date"],
            how="left",
            validate="one_to_one",
        )
    else:
        aligned["market_margin_balance_bn"] = np.nan

    return aligned.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def run_tracer_slice(
    symbol: str,
    start_date: str,
    end_date: str,
    cfg: PipelineConfig | None = None,
) -> dict[str, Any]:
    """Run the end-to-end single-symbol tracer slice and emit Parquet + JSON summary."""
    config = cfg or PipelineConfig()
    bare_sym = _bare_symbol(symbol)
    norm_start = validate_date_key(start_date)
    norm_end = validate_date_key(end_date)
    if norm_start > norm_end:
        raise ValueError(f"start_date ({norm_start}) must be <= end_date ({norm_end})")

    # 1. Fetch Yahoo Finance daily OHLCV (defines the trading calendar)
    bars_df = fetch_yahoo_daily_bars(
        bare_sym,
        config.raw_cache_dir,
        start_date=norm_start,
        end_date=norm_end,
        delay_sec=config.request_delay_sec,
        max_retries=config.max_retries,
    )
    if bars_df.empty:
        raise ValueError(
            f"No Yahoo Finance OHLCV bars returned for {bare_sym} in [{norm_start}, {norm_end}]"
        )

    trade_dates = bars_df["trade_date"].astype(str).tolist()

    # 2. Fetch and aggregate TWSE public SBL daily transactions per trading day
    raw_sbl_frames: list[pd.DataFrame] = []
    for dt in trade_dates:
        day_df = fetch_sbl_day_twse(
            dt,
            config.raw_cache_dir,
            delay_sec=config.request_delay_sec,
            stock_no=bare_sym,
            max_retries=config.max_retries,
            rate_min_pct=config.rate_min_pct,
            rate_max_pct=config.rate_max_pct,
        )
        if not day_df.empty:
            raw_sbl_frames.append(day_df)

    raw_sbl_df = (
        pd.concat(raw_sbl_frames, ignore_index=True)
        if raw_sbl_frames
        else pd.DataFrame()
    )
    sbl_daily_df = aggregate_sbl_daily(raw_sbl_df)

    # 3. Fetch FinMind stock & market margin balances
    stock_margin_df = fetch_finmind_stock_margin(
        bare_sym,
        config.raw_cache_dir,
        start_date=norm_start,
        end_date=norm_end,
        delay_sec=config.request_delay_sec,
        max_retries=config.max_retries,
    )
    market_margin_df = fetch_finmind_market_margin(
        config.raw_cache_dir,
        start_date=norm_start,
        end_date=norm_end,
        delay_sec=config.request_delay_sec,
        max_retries=config.max_retries,
    )

    # 4. Strict <= t alignment, causal features, then future horizon targets
    aligned_df = _align_symbol_sources(
        bare_sym,
        bars_df,
        sbl_daily_df,
        stock_margin_df,
        market_margin_df,
    )
    featured_df = build_symbol_features(
        aligned_df,
        lookback_windows=config.lookback_windows,
    )
    dataset_df = attach_horizon_targets(
        featured_df,
        horizons=config.horizons,
    )

    # 5. Embargoed 1-fold chronological split verification (D-09)
    split_info = compute_embargoed_split(
        dataset_df["trade_date"].astype(str).tolist(),
        embargo_days=config.embargo_days,
    )

    # 6. Atomic Parquet & JSON summary output (D-10)
    parquet_path = safe_cache_path(
        config.processed_dir,
        f"tracer_{bare_sym}_{norm_start}_{norm_end}.parquet",
    )
    summary_path = safe_cache_path(
        config.processed_dir,
        f"tracer_{bare_sym}_{norm_start}_{norm_end}_summary.json",
    )
    atomic_write_parquet(parquet_path, dataset_df)

    row_count = int(len(dataset_df))
    sbl_active_days = int((dataset_df["trade_count"] > 0).sum())
    sbl_zero_trade_days = int(row_count - sbl_active_days)
    outlier_days = int(dataset_df["has_rate_outlier"].sum())

    summary: dict[str, Any] = {
        "symbol": bare_sym,
        "start_date": norm_start,
        "end_date": norm_end,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": row_count,
        "sbl_active_days": sbl_active_days,
        "sbl_zero_trade_days": sbl_zero_trade_days,
        "outlier_days": outlier_days,
        "missing_rates": {
            "sbl_vwap_rate": float(dataset_df["vwap_rate"].isna().mean()),
            "close": float(dataset_df["close"].isna().mean()),
            "margin_balance": float(dataset_df["margin_balance"].isna().mean()),
            "market_margin_balance_bn": float(
                dataset_df["market_margin_balance_bn"].isna().mean()
            ),
        },
        "lookback_windows": list(config.lookback_windows),
        "horizons": list(config.horizons),
        "split": split_info,
        "columns": list(dataset_df.columns),
        "parquet_path": str(parquet_path),
        "summary_path": str(summary_path),
    }
    atomic_write_json(summary_path, summary)
    return summary
