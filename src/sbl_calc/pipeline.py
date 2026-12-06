"""Phase 1 SBL data & feature pipeline: single-symbol tracer and full-market CLI orchestrator."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.cache import (
    atomic_write_json,
    atomic_write_parquet,
    read_json,
    safe_cache_path,
    validate_date_key,
    validate_symbol_key,
)
from sbl_calc.config import EMBARGO_DAYS, PipelineConfig
from sbl_calc.data.market_fetcher import (
    MARKET_MARGIN_COLUMNS,
    STOCK_MARGIN_COLUMNS,
    YAHOO_BAR_COLUMNS,
    _parse_finmind_market_margin_payload,
    _parse_finmind_stock_margin_payload,
    backfill_market_data,
    compute_warmup_start_date,
    fetch_finmind_market_margin,
    fetch_finmind_stock_margin,
    fetch_yahoo_daily_bars,
    finmind_market_margin_cache_path,
    finmind_stock_margin_cache_path,
    parse_bars,
    yahoo_chart_cache_path,
)
from sbl_calc.data.quality_gate import run_quality_gate
from sbl_calc.data.sbl_fetcher import (
    DAILY_SBL_COLUMNS,
    RAW_SBL_COLUMNS,
    aggregate_sbl_daily,
    backfill_sbl_range,
    fetch_sbl_day_twse,
    load_sbl_from_csv,
    parse_tpex_sbl_payload,
    parse_twse_sbl_payload,
    sbl_tpex_cache_path,
    sbl_twse_cache_path,
)
from sbl_calc.features.builder import (
    attach_horizon_targets,
    build_panel_features,
    build_symbol_features,
    list_feature_columns,
)
from sbl_calc.features.leakage_audit import run_leakage_audit
from sbl_calc.features.targets import list_target_columns
from sbl_calc.splits.walk_forward import (
    VALID_SPLIT_MODES,
    generate_walk_forward_splits,
    save_walk_forward_splits,
)


def _bare_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if cleaned.endswith(".TWO"):
        cleaned = cleaned[:-4]
    elif cleaned.endswith(".TW"):
        cleaned = cleaned[:-3]
    return validate_symbol_key(cleaned)


def _iter_weekdays(start_date: str, end_date: str) -> list[str]:
    start = date.fromisoformat(validate_date_key(start_date))
    end = date.fromisoformat(validate_date_key(end_date))
    if end < start:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")
    days: list[str] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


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

    # 2. Fetch and aggregate TWSE public SBL daily transactions per trading day.
    # When cfg.sbl_csv_path is set, load from the pre-existing CSV instead of live API.
    raw_sbl_frames: list[pd.DataFrame] = []
    csv_path = getattr(config, "sbl_csv_path", None)
    if csv_path:
        raw_sbl_df = load_sbl_from_csv(
            csv_path,
            market="CSV",
            start_date=norm_start,
            end_date=norm_end,
            symbols=[bare_sym],
            rate_min_pct=config.rate_min_pct,
            rate_max_pct=config.rate_max_pct,
        )
        raw_sbl_frames = [raw_sbl_df] if not raw_sbl_df.empty else []
    else:
        for dt in trade_dates:
            day_df = fetch_sbl_day_twse(
                dt,
                config.raw_cache_dir,
                delay_sec=config.request_delay_sec,
                stock_no=bare_sym,
                max_retries=config.max_retries,
                rate_min_pct=config.rate_min_pct,
                rate_max_pct=config.rate_max_pct,
                max_backoff_sec=config.max_backoff_sec,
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
    split_info = generate_walk_forward_splits(
        dataset_df["trade_date"].astype(str).tolist(),
        mode="expanding",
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
        "sbl_markets_fetched": ["TWSE"],
        "sbl_rows_by_market": {"TWSE": sbl_active_days, "TPEx": 0},
        "tpex_provenance": {"status": "out_of_scope", "scope_decision": "D-11"},
        "lookback_windows": list(config.lookback_windows),
        "horizons": list(config.horizons),
        "split": split_info,
        "columns": list(dataset_df.columns),
        "parquet_path": str(parquet_path),
        "summary_path": str(summary_path),
    }
    atomic_write_json(summary_path, summary)
    return summary


def _quantile_stats(values: np.ndarray) -> dict[str, float | int]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "count": 0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    return {
        "count": int(finite.size),
        "min": round(float(np.min(finite)), 4),
        "p10": round(float(np.percentile(finite, 10)), 4),
        "p25": round(float(np.percentile(finite, 25)), 4),
        "p50": round(float(np.percentile(finite, 50)), 4),
        "p75": round(float(np.percentile(finite, 75)), 4),
        "p90": round(float(np.percentile(finite, 90)), 4),
        "max": round(float(np.max(finite)), 4),
        "mean": round(float(np.mean(finite)), 4),
    }


def compute_liquidity_eda_summary(feature_df: pd.DataFrame) -> dict[str, Any]:
    """Compute empirical trailing 60-day SBL active-day distributions and data-driven liquidity tiers."""
    base: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": 60,
        "symbol_count": 0,
        "overall": _quantile_stats(np.array([], dtype=float)),
        "by_market": {},
        "by_asset_type": {},
        "by_market_asset_type": {},
        "tier_cutoffs": {"illiquid_lt": 0.0, "moderate_lt": 0.0, "active_gte": 0.0},
        "tier_counts": {"active": 0, "moderate": 0, "illiquid": 0},
        "symbol_tiers": {},
    }
    if feature_df is None or feature_df.empty or "symbol" not in feature_df.columns:
        return base

    df = feature_df.copy()
    if "trade_date" in df.columns:
        df = df.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.sort_values(["symbol"], kind="mergesort").reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for sym, grp in df.groupby("symbol", sort=True):
        sym_str = str(sym)
        if "market" in grp.columns and grp["market"].dropna().any():
            market = str(grp["market"].dropna().iloc[-1])
        else:
            market = "TWSE"
        if "asset_type" in grp.columns and grp["asset_type"].dropna().any():
            asset_type = str(grp["asset_type"].dropna().iloc[-1])
        else:
            asset_type = "ETF" if sym_str.startswith("00") else "stock"

        if "sbl_has_trade" in grp.columns:
            has_trade = pd.to_numeric(grp["sbl_has_trade"], errors="coerce").fillna(0.0)
            active_60d = float(has_trade.tail(60).sum())
        elif "sbl_active_ratio_60d" in grp.columns:
            ratio = float(
                pd.to_numeric(grp["sbl_active_ratio_60d"], errors="coerce")
                .fillna(0.0)
                .iloc[-1]
            )
            active_60d = ratio * float(min(len(grp), 60))
        elif "trade_count" in grp.columns:
            tc = pd.to_numeric(grp["trade_count"], errors="coerce").fillna(0.0)
            active_60d = float((tc > 0).tail(60).sum())
        else:
            active_60d = 0.0

        records.append(
            {
                "symbol": sym_str,
                "market": market,
                "asset_type": asset_type,
                "active_days_60d": active_60d,
            }
        )

    sym_df = pd.DataFrame.from_records(records)
    counts = sym_df["active_days_60d"].to_numpy(dtype=float)
    overall_stats = _quantile_stats(counts)
    p25 = float(overall_stats["p25"])
    p75 = float(overall_stats["p75"])

    symbol_tiers: dict[str, str] = {}
    tier_counts: dict[str, int] = {"active": 0, "moderate": 0, "illiquid": 0}
    for row in records:
        val = float(row["active_days_60d"])
        if p75 > p25:
            if val >= p75:
                tier = "active"
            elif val >= p25:
                tier = "moderate"
            else:
                tier = "illiquid"
        else:
            if val > p75:
                tier = "active"
            elif val > 0.0 and val >= p25:
                tier = "moderate"
            else:
                tier = "illiquid"
        symbol_tiers[row["symbol"]] = tier
        tier_counts[tier] += 1

    by_market: dict[str, dict[str, float | int]] = {}
    for mkt, grp in sym_df.groupby("market", sort=True):
        by_market[str(mkt)] = _quantile_stats(
            grp["active_days_60d"].to_numpy(dtype=float)
        )

    by_asset_type: dict[str, dict[str, float | int]] = {}
    for atype, grp in sym_df.groupby("asset_type", sort=True):
        by_asset_type[str(atype)] = _quantile_stats(
            grp["active_days_60d"].to_numpy(dtype=float)
        )

    by_market_asset: dict[str, dict[str, float | int]] = {}
    for (mkt, atype), grp in sym_df.groupby(["market", "asset_type"], sort=True):
        by_market_asset[f"{mkt}:{atype}"] = _quantile_stats(
            grp["active_days_60d"].to_numpy(dtype=float)
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": 60,
        "symbol_count": int(len(sym_df)),
        "overall": overall_stats,
        "by_market": by_market,
        "by_asset_type": by_asset_type,
        "by_market_asset_type": by_market_asset,
        "tier_cutoffs": {
            "illiquid_lt": p25,
            "moderate_lt": p75,
            "active_gte": p75,
        },
        "tier_counts": tier_counts,
        "symbol_tiers": symbol_tiers,
    }


def _load_offline_sbl(
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    symbols: list[str] | None,
) -> pd.DataFrame:
    csv_path = getattr(cfg, "sbl_csv_path", None)
    if csv_path and Path(csv_path).is_file():
        return load_sbl_from_csv(
            csv_path,
            market="CSV",
            start_date=start_date,
            end_date=end_date,
            symbols=symbols,
            rate_min_pct=cfg.rate_min_pct,
            rate_max_pct=cfg.rate_max_pct,
        )

    precomputed = cfg.processed_dir / "sbl_daily_clean.parquet"
    if not precomputed.is_file():
        precomputed = cfg.processed_dir / "sbl_daily.parquet"
    if precomputed.is_file():
        df = pd.read_parquet(precomputed)
        if not df.empty and "trade_date" in df.columns:
            dates = df["trade_date"].astype(str).str.slice(0, 10)
            df = df[(dates >= start_date) & (dates <= end_date)].copy()
        if symbols and not df.empty and "symbol" in df.columns:
            sym_set = {_bare_symbol(s) for s in symbols}
            df = df[df["symbol"].astype(str).isin(sym_set)].copy()
        return df.reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    sym_set = {_bare_symbol(s) for s in symbols} if symbols else None
    for trade_date in _iter_weekdays(start_date, end_date):
        twse_path = sbl_twse_cache_path(cfg.raw_cache_dir, trade_date)
        twse_payload = read_json(twse_path)
        if isinstance(twse_payload, dict):
            part = parse_twse_sbl_payload(
                twse_payload,
                trade_date,
                str(twse_path),
                rate_min_pct=cfg.rate_min_pct,
                rate_max_pct=cfg.rate_max_pct,
            )
            if not part.empty:
                frames.append(part)
        # TPEx reading disabled: TPEx SBL public endpoint is dead; use cfg.sbl_csv_path instead.

    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(RAW_SBL_COLUMNS))
    )
    if sym_set is not None and not combined.empty:
        combined = combined[combined["symbol"].astype(str).isin(sym_set)].copy()
    return aggregate_sbl_daily(combined)


def _load_offline_market(
    universe_symbols: list[str],
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    warmup_start = compute_warmup_start_date(start_date)
    sym_set = set(universe_symbols)

    ohlcv_pq = cfg.processed_dir / "ohlcv.parquet"
    if ohlcv_pq.is_file():
        ohlcv_df = pd.read_parquet(ohlcv_pq)
        if not ohlcv_df.empty:
            dates = ohlcv_df["trade_date"].astype(str).str.slice(0, 10)
            ohlcv_df = ohlcv_df[(dates >= warmup_start) & (dates <= end_date)].copy()
            if sym_set:
                ohlcv_df = ohlcv_df[ohlcv_df["symbol"].astype(str).isin(sym_set)].copy()
        ohlcv_df = ohlcv_df.reset_index(drop=True)
    else:
        ohlcv_frames: list[pd.DataFrame] = []
        for sym in universe_symbols:
            cpath = yahoo_chart_cache_path(cfg.raw_cache_dir, sym, interval="1d", rng="5y")
            payload = read_json(cpath)
            if not isinstance(payload, dict):
                continue
            bars = parse_bars(payload)
            if not bars:
                continue
            recs = [
                {
                    "trade_date": b["date"],
                    "symbol": sym,
                    "open": float(b["open"]),
                    "high": float(b["high"]),
                    "low": float(b["low"]),
                    "close": float(b["close"]),
                    "volume": int(b["volume"]),
                }
                for b in bars
                if warmup_start <= b["date"] <= end_date
            ]
            if recs:
                ohlcv_frames.append(
                    pd.DataFrame.from_records(recs, columns=list(YAHOO_BAR_COLUMNS))
                )
        ohlcv_df = (
            pd.concat(ohlcv_frames, ignore_index=True)
            .sort_values(["symbol", "trade_date"])
            .reset_index(drop=True)
            if ohlcv_frames
            else pd.DataFrame(columns=list(YAHOO_BAR_COLUMNS))
        )

    sm_pq = cfg.processed_dir / "stock_margin.parquet"
    if sm_pq.is_file():
        stock_margin_df = pd.read_parquet(sm_pq)
        if not stock_margin_df.empty:
            dates = stock_margin_df["trade_date"].astype(str).str.slice(0, 10)
            stock_margin_df = stock_margin_df[
                (dates >= warmup_start) & (dates <= end_date)
            ].copy()
            if sym_set:
                stock_margin_df = stock_margin_df[
                    stock_margin_df["symbol"].astype(str).isin(sym_set)
                ].copy()
        stock_margin_df = stock_margin_df.reset_index(drop=True)
    else:
        sm_frames: list[pd.DataFrame] = []
        for sym in universe_symbols:
            cpath = finmind_stock_margin_cache_path(cfg.raw_cache_dir, sym)
            payload = read_json(cpath)
            if not isinstance(payload, dict):
                continue
            part = _parse_finmind_stock_margin_payload(payload, sym)
            if not part.empty:
                part = part[
                    (part["trade_date"] >= warmup_start) & (part["trade_date"] <= end_date)
                ]
                if not part.empty:
                    sm_frames.append(part)
        stock_margin_df = (
            pd.concat(sm_frames, ignore_index=True)
            .sort_values(["symbol", "trade_date"])
            .reset_index(drop=True)
            if sm_frames
            else pd.DataFrame(columns=list(STOCK_MARGIN_COLUMNS))
        )

    mm_pq = cfg.processed_dir / "market_margin.parquet"
    if mm_pq.is_file():
        market_margin_df = pd.read_parquet(mm_pq)
        if not market_margin_df.empty:
            dates = market_margin_df["trade_date"].astype(str).str.slice(0, 10)
            market_margin_df = market_margin_df[
                (dates >= warmup_start) & (dates <= end_date)
            ].copy()
        market_margin_df = market_margin_df.reset_index(drop=True)
    else:
        cpath = finmind_market_margin_cache_path(cfg.raw_cache_dir)
        payload = read_json(cpath)
        if isinstance(payload, dict):
            market_margin_df = _parse_finmind_market_margin_payload(payload)
            if not market_margin_df.empty:
                market_margin_df = market_margin_df[
                    (market_margin_df["trade_date"] >= warmup_start)
                    & (market_margin_df["trade_date"] <= end_date)
                ].reset_index(drop=True)
        else:
            market_margin_df = pd.DataFrame(columns=list(MARKET_MARGIN_COLUMNS))

    return ohlcv_df, stock_margin_df, market_margin_df


def run_full_pipeline(
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    *,
    symbols: list[str] | None = None,
    split_mode: str = "expanding",
    rolling_train_days: int | None = None,
    offline_cache_only: bool = False,
    initial_train_days: int = 252,
    val_days: int = 60,
    step_days: int = 60,
) -> dict[str, Any]:
    """Run the full-market Phase 1 pipeline with mandatory quality & zero-leakage gates (D-01..D-10)."""
    norm_start = validate_date_key(start_date)
    norm_end = validate_date_key(end_date)
    if norm_start > norm_end:
        raise ValueError(f"start_date ({norm_start}) must be <= end_date ({norm_end})")
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(
            f"Unsupported split_mode: {split_mode!r}; expected one of {sorted(VALID_SPLIT_MODES)}"
        )
    if rolling_train_days is not None and rolling_train_days <= 0:
        raise ValueError("rolling_train_days must be a positive integer")

    norm_symbols = [_bare_symbol(s) for s in symbols] if symbols else None

    # 1. Ingestion (or offline cache load)
    if offline_cache_only:
        sbl_daily_df = _load_offline_sbl(norm_start, norm_end, cfg, norm_symbols)
        if norm_symbols:
            universe_symbols = sorted(set(norm_symbols))
        elif not sbl_daily_df.empty and "symbol" in sbl_daily_df.columns:
            universe_symbols = sorted(sbl_daily_df["symbol"].dropna().astype(str).unique().tolist())
        else:
            universe_symbols = []
        ohlcv_df, stock_margin_df, market_margin_df = _load_offline_market(
            universe_symbols, norm_start, norm_end, cfg
        )
    else:
        sbl_daily_df = backfill_sbl_range(norm_start, norm_end, cfg)
        if norm_symbols and not sbl_daily_df.empty:
            sym_set = set(norm_symbols)
            sbl_daily_df = sbl_daily_df[
                sbl_daily_df["symbol"].astype(str).isin(sym_set)
            ].reset_index(drop=True)
        if norm_symbols:
            mkt_lookup = (
                dict(zip(sbl_daily_df["symbol"].astype(str), sbl_daily_df["market"].astype(str)))
                if not sbl_daily_df.empty
                else {}
            )
            universe_df = pd.DataFrame(
                [
                    {"symbol": sym, "market": mkt_lookup.get(sym, "TWSE")}
                    for sym in sorted(set(norm_symbols))
                ]
            )
        elif not sbl_daily_df.empty:
            universe_df = (
                sbl_daily_df[["symbol", "market"]]
                .drop_duplicates(subset=["symbol"], keep="last")
                .reset_index(drop=True)
            )
        else:
            universe_df = pd.DataFrame(columns=["symbol", "market"])

        market_paths = backfill_market_data(universe_df, norm_start, norm_end, cfg)
        ohlcv_df = pd.read_parquet(market_paths["ohlcv"])
        stock_margin_df = pd.read_parquet(market_paths["stock_margin"])
        market_margin_df = pd.read_parquet(market_paths["market_margin"])

    # 2. Mandatory Data Quality & Anti-Fake Gate (D-03)
    quality_report_path = cfg.processed_dir / "data_quality_report.json"
    qg_result = run_quality_gate(
        sbl_daily_df,
        ohlcv_df,
        stock_margin_df,
        market_margin_df,
        cfg,
        report_path=quality_report_path,
    )

    # 3. Shared pure multi-window feature engineering & multi-horizon target labeling (D-04, D-05, D-08)
    featured_df = build_panel_features(
        qg_result.aligned_panel,
        lookback_windows=cfg.lookback_windows,
    )
    feature_target_df = attach_horizon_targets(
        featured_df,
        horizons=cfg.horizons,
    )

    # 4. Mandatory Automated Zero-Leakage Audit Gate (D-07, T-01-07)
    audit_result = run_leakage_audit(
        qg_result.aligned_panel,
        feature_target_df,
        cfg,
    )
    leakage_report_path = cfg.processed_dir / "leakage_audit_report.json"
    atomic_write_json(leakage_report_path, audit_result.to_dict())
    if not audit_result.passed:
        raise RuntimeError(
            "Zero-leakage audit failed; refusing to materialize final Parquet dataset. "
            f"leaking_columns={audit_result.leaking_columns}, "
            f"zero_fill_target_violations={audit_result.zero_fill_target_violations}"
        )

    # 5. Deterministic Walk-Forward split persistence (D-09, T-01-08)
    trading_dates = (
        sorted(feature_target_df["trade_date"].dropna().astype(str).unique().tolist())
        if not feature_target_df.empty and "trade_date" in feature_target_df.columns
        else []
    )
    folds = generate_walk_forward_splits(
        trading_dates,
        mode=split_mode,
        initial_train_days=initial_train_days,
        val_days=val_days,
        step_days=step_days,
        embargo_days=cfg.embargo_days,
        max_horizon=max(cfg.horizons),
        rolling_train_days=rolling_train_days,
    )
    splits_path = cfg.processed_dir / "walk_forward_splits.json"
    save_walk_forward_splits(
        folds,
        splits_path,
        metadata={
            "start_date": norm_start,
            "end_date": norm_end,
            "split_mode": split_mode,
            "embargo_days": cfg.embargo_days,
            "max_horizon": max(cfg.horizons),
            "rolling_train_days": rolling_train_days,
            "trading_days_total": len(trading_dates),
        },
    )

    # 6. Empirical 60-day liquidity-tier EDA summary
    liquidity_summary = compute_liquidity_eda_summary(feature_target_df)
    liquidity_path = cfg.processed_dir / "liquidity_eda_summary.json"
    atomic_write_json(liquidity_path, liquidity_summary)

    # 7. Atomic Parquet materialization (D-10)
    sbl_clean_path = cfg.processed_dir / "sbl_daily_clean.parquet"
    features_targets_path = cfg.processed_dir / "features_targets.parquet"
    atomic_write_parquet(sbl_clean_path, qg_result.sbl_daily)
    atomic_write_parquet(features_targets_path, feature_target_df)

    # 8. Schema & build summary JSON (D-10)
    schema_summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "start_date": norm_start,
        "end_date": norm_end,
        "offline_cache_only": bool(offline_cache_only),
        "split_mode": split_mode,
        "embargo_days": int(cfg.embargo_days),
        "lookback_windows": list(cfg.lookback_windows),
        "horizons": list(cfg.horizons),
        "row_counts": {
            "sbl_daily_clean": int(len(qg_result.sbl_daily)),
            "features_targets": int(len(feature_target_df)),
            "symbols": (
                int(feature_target_df["symbol"].nunique())
                if not feature_target_df.empty and "symbol" in feature_target_df.columns
                else 0
            ),
            "trading_days": int(len(trading_dates)),
            "walk_forward_folds": int(len(folds)),
        },
        "feature_columns": list_feature_columns(cfg.lookback_windows),
        "target_columns": list_target_columns(cfg.horizons),
        "dtypes": {str(c): str(dt) for c, dt in feature_target_df.dtypes.items()},
        "leakage_audit_passed": bool(audit_result.passed),
        "artifacts": {
            "sbl_daily_clean": str(sbl_clean_path),
            "features_targets": str(features_targets_path),
            "walk_forward_splits": str(splits_path),
            "data_quality_report": str(quality_report_path),
            "leakage_audit_report": str(leakage_report_path),
            "liquidity_eda_summary": str(liquidity_path),
        },
    }
    schema_path = cfg.processed_dir / "dataset_schema_summary.json"
    atomic_write_json(schema_path, schema_summary)
    schema_summary["artifacts"]["dataset_schema_summary"] = str(schema_path)
    return schema_summary


def _parse_symbols_arg(raw_symbols: list[str] | None) -> list[str] | None:
    if not raw_symbols:
        return None
    parsed: list[str] = []
    for item in raw_symbols:
        for token in str(item).split(","):
            cleaned = token.strip()
            if cleaned:
                parsed.append(_bare_symbol(cleaned))
    return parsed or None


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Phase 1 full-market SBL data pipeline."""
    parser = argparse.ArgumentParser(
        prog="python -m sbl_calc.pipeline",
        description="Build cleaned Taiwan SBL Parquet datasets, causal features, targets, and embargoed Walk-Forward splits.",
    )
    parser.add_argument(
        "--start-date",
        required=True,
        help="Inclusive start date in ISO format (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        required=True,
        help="Inclusive end date in ISO format (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--split-mode",
        choices=sorted(VALID_SPLIT_MODES),
        default="expanding",
        help="Walk-Forward split mode: expanding (default) or rolling.",
    )
    parser.add_argument(
        "--rolling-train-days",
        type=int,
        default=None,
        help="Training window length in trading days when --split-mode=rolling.",
    )
    parser.add_argument(
        "--embargo-days",
        type=int,
        default=EMBARGO_DAYS,
        help="Purge/embargo trading days between train and validation (>= max horizon, default 20).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional subset of Taiwan symbols (space- or comma-separated, e.g. 2330 2317).",
    )
    parser.add_argument(
        "--offline-cache-only",
        action="store_true",
        help="Build strictly from existing local raw/processed caches without making HTTP requests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for Parquet datasets and JSON audit/split summaries.",
    )
    parser.add_argument(
        "--raw-cache-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for raw JSON API caches.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and non-zero on validation or audit failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        norm_start = validate_date_key(args.start_date)
        norm_end = validate_date_key(args.end_date)
        symbols = _parse_symbols_arg(args.symbols)
        cfg = PipelineConfig(
            embargo_days=int(args.embargo_days),
            raw_cache_dir=Path(args.raw_cache_dir),
            processed_dir=Path(args.output_dir),
        )
        summary = run_full_pipeline(
            norm_start,
            norm_end,
            cfg,
            symbols=symbols,
            split_mode=args.split_mode,
            rolling_train_days=args.rolling_train_days,
            offline_cache_only=bool(args.offline_cache_only),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
