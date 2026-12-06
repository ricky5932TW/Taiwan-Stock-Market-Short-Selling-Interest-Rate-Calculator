"""Unit, parity, leakage-audit, Walk-Forward split, and pipeline tests for Phase 1 Plan 01-03."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbl_calc.cache import atomic_write_parquet
from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS, PipelineConfig
from sbl_calc.features.builder import (
    build_panel_features,
    build_symbol_features,
    list_feature_columns,
)
from sbl_calc.features.leakage_audit import LeakageAuditResult, run_leakage_audit
from sbl_calc.features.targets import attach_horizon_targets, list_target_columns
from sbl_calc.pipeline import (
    build_arg_parser,
    compute_liquidity_eda_summary,
    main as pipeline_main,
    run_full_pipeline,
)
from sbl_calc.splits.walk_forward import (
    WalkForwardFold,
    generate_walk_forward_splits,
    load_walk_forward_splits,
    save_walk_forward_splits,
)


def _generate_trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_symbol_frame(
    symbol: str,
    trade_dates: list[str],
    *,
    market: str = "TWSE",
    asset_type: str = "stock",
    base_close: float = 100.0,
    base_rate: float = 1.5,
    leading_no_trade_days: int = 3,
    zero_stretch: tuple[int, int] = (20, 45),
) -> pd.DataFrame:
    """Create a deterministic aligned single-symbol frame for feature/target testing."""
    n = len(trade_dates)
    rows: list[dict[str, object]] = []
    for i, dt in enumerate(trade_dates):
        close_px = round(base_close + i * 0.4 + math.sin(i * 0.3) * 2.5, 4)
        open_px = round(close_px - 0.5, 4)
        high_px = round(max(open_px, close_px) + 1.8, 4)
        low_px = round(min(open_px, close_px) - 1.4, 4)
        volume = 1_000_000 + i * 15_000
        margin_bal = 10_000.0 + i * 25.0
        mkt_margin = 3000.0 + i * 3.0

        in_zero_stretch = zero_stretch[0] <= i < zero_stretch[1]
        has_trade = (i >= leading_no_trade_days) and (not in_zero_stretch) and (i % 2 == 0 or i < 15)
        if has_trade:
            vwap_rate = round(base_rate + (i % 7) * 0.2, 4)
            max_rate = round(vwap_rate + 0.35, 4)
            total_shares = float((10 + (i % 5) * 5) * 1000)
            trade_count = 2 + (i % 3)
        else:
            vwap_rate = np.nan
            max_rate = np.nan
            total_shares = 0.0
            trade_count = 0

        rows.append(
            {
                "trade_date": dt,
                "symbol": symbol,
                "market": market,
                "asset_type": asset_type,
                "open": open_px,
                "high": high_px,
                "low": low_px,
                "close": close_px,
                "volume": volume,
                "vwap_rate": vwap_rate,
                "max_rate": max_rate,
                "total_shares": total_shares,
                "trade_count": trade_count,
                "margin_balance": margin_bal,
                "market_margin_balance_bn": mkt_margin,
            }
        )
    return pd.DataFrame(rows)


def test_feature_builder_all_five_windows_and_values() -> None:
    """Verify all 5/20/60/120/240d SBL, price/volatility, and margin features (D-08)."""
    trade_dates = _generate_trading_dates(date(2024, 1, 2), 260)
    raw = _make_symbol_frame("2330", trade_dates, leading_no_trade_days=3)

    feat_df = build_symbol_features(raw, LOOKBACK_WINDOWS)
    expected_cols = list_feature_columns(LOOKBACK_WINDOWS)

    assert len(feat_df) == 260
    assert set(expected_cols).issubset(set(feat_df.columns))

    # All 5 lookback windows must be present across SBL, price/vol, and margin families
    for w in (5, 20, 60, 120, 240):
        for prefix in (
            "sbl_active_ratio",
            "sbl_cum_shares",
            "sbl_vwap_mean",
            "sbl_vwap_std",
            "sbl_vwap_q50",
            "sbl_vwap_q75",
            "sbl_vwap_q90",
            "sbl_max_rate",
            "ret_log",
            "realized_vol_ann",
            "parkinson_vol_ann",
            "atr_pct",
            "volume_log_mean",
            "margin_bal_chg",
            "margin_to_vol",
            "market_margin_chg",
        ):
            assert f"{prefix}_{w}d" in feat_df.columns

    # Leading zero-trade days: never backfilled, days_since_last_trade is NaN
    assert feat_df.loc[0:2, "last_valid_vwap_rate"].isna().all()
    assert feat_df.loc[0:2, "last_valid_max_rate"].isna().all()
    assert feat_df.loc[0:2, "days_since_last_trade"].isna().all()

    # First trade at index 3 sets days_since_last_trade == 0.0
    assert feat_df.loc[3, "days_since_last_trade"] == 0.0
    assert feat_df.loc[3, "last_valid_vwap_rate"] == pytest.approx(raw.loc[3, "vwap_rate"])

    # Inside zero-trade stretch (20..44), days_since_last_trade increments monotonically
    # Last trade before index 20 is index 18 (even)
    assert feat_df.loc[20, "days_since_last_trade"] == 2.0
    assert feat_df.loc[25, "days_since_last_trade"] == 7.0
    assert feat_df.loc[25, "last_valid_vwap_rate"] == pytest.approx(raw.loc[18, "vwap_rate"])

    # Exact spot-check for 5d features at index 10
    idx = 10
    expected_ret_log_5d = math.log(raw.loc[idx, "close"] / raw.loc[idx - 5, "close"])
    assert feat_df.loc[idx, "ret_log_5d"] == pytest.approx(expected_ret_log_5d)

    expected_margin_chg_5d = (
        raw.loc[idx, "margin_balance"] - raw.loc[idx - 5, "margin_balance"]
    ) / raw.loc[idx - 5, "margin_balance"]
    assert feat_df.loc[idx, "margin_bal_chg_5d"] == pytest.approx(expected_margin_chg_5d)

    expected_mkt_chg_5d = (
        raw.loc[idx, "market_margin_balance_bn"]
        - raw.loc[idx - 5, "market_margin_balance_bn"]
    ) / raw.loc[idx - 5, "market_margin_balance_bn"]
    assert feat_df.loc[idx, "market_margin_chg_5d"] == pytest.approx(expected_mkt_chg_5d)

    expected_cum_shares_5d = float(raw.loc[idx - 4 : idx, "total_shares"].sum())
    assert feat_df.loc[idx, "sbl_cum_shares_5d"] == pytest.approx(expected_cum_shares_5d)

    # Longest lookback window (240d) must be populated at the end of a 260-day history
    assert np.isfinite(feat_df.loc[255, "ret_log_240d"])
    assert np.isfinite(feat_df.loc[255, "realized_vol_ann_240d"])
    assert np.isfinite(feat_df.loc[255, "parkinson_vol_ann_240d"])
    assert np.isfinite(feat_df.loc[255, "atr_pct_240d"])
    assert np.isfinite(feat_df.loc[255, "margin_bal_chg_240d"])
    assert np.isfinite(feat_df.loc[255, "market_margin_chg_240d"])

    # Empty frame returns canonical feature columns
    empty_out = build_symbol_features(raw.iloc[0:0], LOOKBACK_WINDOWS)
    assert empty_out.empty
    assert set(expected_cols).issubset(set(empty_out.columns))


def test_batch_vs_single_symbol_feature_parity() -> None:
    """Batch build_panel_features must be bit-identical to single-symbol build_symbol_features."""
    trade_dates = _generate_trading_dates(date(2024, 6, 3), 130)
    df_2330 = _make_symbol_frame("2330", trade_dates, base_close=900.0, base_rate=1.2)
    df_0050 = _make_symbol_frame(
        "0050", trade_dates, asset_type="ETF", base_close=180.0, base_rate=0.6
    )
    df_6488 = _make_symbol_frame(
        "6488", trade_dates, market="TPEx", base_close=420.0, base_rate=3.4
    )

    # Shuffle input order to ensure sorting inside build_panel_features is deterministic
    panel = (
        pd.concat([df_6488, df_2330, df_0050], ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    panel_features = build_panel_features(panel, LOOKBACK_WINDOWS)

    for sym, sym_raw in [("0050", df_0050), ("2330", df_2330), ("6488", df_6488)]:
        online_features = build_symbol_features(sym_raw, LOOKBACK_WINDOWS)
        batch_slice = (
            panel_features.loc[panel_features["symbol"] == sym]
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            batch_slice,
            online_features,
            check_exact=True,
        )


def test_attach_horizon_targets_multi_horizon_and_nan_preservation() -> None:
    """Verify 1/3/5/20d targets, exact VWAP/max, per-symbol isolation, and D-05 NaN preservation."""
    trade_dates = _generate_trading_dates(date(2025, 1, 2), 70)
    sym_a = _make_symbol_frame(
        "2330",
        trade_dates,
        base_rate=2.0,
        leading_no_trade_days=0,
        zero_stretch=(15, 42),
    )
    sym_b = _make_symbol_frame(
        "0050",
        trade_dates,
        asset_type="ETF",
        base_rate=0.5,
        leading_no_trade_days=0,
        zero_stretch=(10, 40),
    )
    panel = pd.concat([sym_b, sym_a], ignore_index=True)

    out = attach_horizon_targets(panel, HORIZONS)
    expected_target_cols = list_target_columns(HORIZONS)
    assert set(expected_target_cols).issubset(set(out.columns))

    a_out = out.loc[out["symbol"] == "2330"].reset_index(drop=True)
    b_out = out.loc[out["symbol"] == "0050"].reset_index(drop=True)
    assert len(a_out) == 70
    assert len(b_out) == 70

    # Spot-check exact share-weighted VWAP and max_rate for H=3 at t=1 on 2330 (window indices 2, 3, 4)
    win_a = sym_a.iloc[2:5]
    expected_shares = float(win_a["total_shares"].sum())
    expected_vwap = float((win_a["vwap_rate"] * win_a["total_shares"]).sum() / expected_shares)
    expected_max = float(win_a["max_rate"].max())
    assert a_out.loc[1, "target_has_fill_3"] == 1.0
    assert a_out.loc[1, "target_total_shares_3"] == pytest.approx(expected_shares)
    assert a_out.loc[1, "target_vwap_rate_3"] == pytest.approx(expected_vwap)
    assert a_out.loc[1, "target_max_rate_3"] == pytest.approx(expected_max)

    # Verify D-05 zero-fill NaN preservation and trailing NaN horizons for every symbol & H
    for sym_df in (a_out, b_out):
        for h in HORIZONS:
            fill_col = f"target_has_fill_{h}"
            max_col = f"target_max_rate_{h}"
            vwap_col = f"target_vwap_rate_{h}"
            shares_col = f"target_total_shares_{h}"

            # Trailing H rows must all be NaN (incomplete future horizon)
            tail = sym_df.iloc[-h:]
            assert tail[fill_col].isna().all()
            assert tail[max_col].isna().all()
            assert tail[vwap_col].isna().all()
            assert tail[shares_col].isna().all()

            # Zero-fill windows: target_has_fill == 0, total_shares == 0, rates strictly NaN
            zero_rows = sym_df.loc[sym_df[fill_col] == 0.0]
            filled_rows = sym_df.loc[sym_df[fill_col] == 1.0]
            assert len(zero_rows) > 0, f"Expected zero-fill windows for H={h}"
            assert len(filled_rows) > 0, f"Expected filled windows for H={h}"
            assert zero_rows[max_col].isna().all()
            assert zero_rows[vwap_col].isna().all()
            assert (zero_rows[shares_col] == 0.0).all()
            assert (sym_df[max_col] == 0.0).sum() == 0
            assert (sym_df[vwap_col] == 0.0).sum() == 0
            assert filled_rows[max_col].notna().all()
            assert filled_rows[vwap_col].notna().all()
            assert (filled_rows[shares_col] > 0.0).all()

    # Empty DataFrame handling
    empty_out = attach_horizon_targets(panel.iloc[0:0], HORIZONS)
    assert empty_out.empty
    assert set(expected_target_cols).issubset(set(empty_out.columns))


def test_leakage_audit_passes_clean_and_catches_lookahead() -> None:
    """Verify future-perturbation invariance passes clean features and catches lookahead (D-07, T-01-07)."""
    trade_dates = _generate_trading_dates(date(2025, 1, 2), 80)
    panel = pd.concat(
        [
            _make_symbol_frame("2330", trade_dates, base_close=900.0, base_rate=1.8),
            _make_symbol_frame("0050", trade_dates, asset_type="ETF", base_close=180.0, base_rate=0.7),
        ],
        ignore_index=True,
    )
    cfg = PipelineConfig()
    feat_df = build_panel_features(panel, cfg.lookback_windows)
    ft_df = attach_horizon_targets(feat_df, cfg.horizons)

    clean_res = run_leakage_audit(panel, ft_df, cfg)
    assert isinstance(clean_res, LeakageAuditResult)
    assert clean_res.passed is True
    assert len(clean_res.checked_cutoffs) > 0
    assert clean_res.leaking_columns == []
    assert all(count == 0 for count in clean_res.zero_fill_target_violations.values())

    def _leaky_builder(df: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
        out = build_symbol_features(df, windows)
        out["leaky_next_close"] = pd.to_numeric(df["close"], errors="coerce").shift(-1)
        return out

    leaky_res = run_leakage_audit(panel, ft_df, cfg, feature_builder=_leaky_builder)
    assert leaky_res.passed is False
    assert "leaky_next_close" in leaky_res.leaking_columns


def test_leakage_audit_catches_zero_fill_target_violation_and_global_scaling() -> None:
    """Verify auditor flags D-05 zero-fill rate tampering and pre-split global scaling (D-05, D-07)."""
    trade_dates = _generate_trading_dates(date(2025, 1, 2), 80)
    panel = _make_symbol_frame("2330", trade_dates, leading_no_trade_days=0, zero_stretch=(15, 45))
    cfg = PipelineConfig()
    feat_df = build_panel_features(panel, cfg.lookback_windows)
    ft_df = attach_horizon_targets(feat_df, cfg.horizons)

    # Inject D-05 violation: set rate target to 0.0 on a zero-fill horizon row
    bad_target_df = ft_df.copy()
    zero_fill_idx = bad_target_df.index[bad_target_df["target_has_fill_1"] == 0.0][0]
    bad_target_df.loc[zero_fill_idx, "target_max_rate_1"] = 0.0
    target_res = run_leakage_audit(panel, bad_target_df, cfg)
    assert target_res.passed is False
    assert target_res.zero_fill_target_violations["1d"] == 1

    # Inject pre-split global scaling violation on a canonical feature column
    bad_scale_df = ft_df.copy()
    bad_scale_df["ret_log_5d"] = bad_scale_df["ret_log_5d"] - bad_scale_df["ret_log_5d"].mean()
    scale_res = run_leakage_audit(panel, bad_scale_df, cfg)
    assert scale_res.passed is False
    assert "ret_log_5d" in scale_res.leaking_columns


def test_walk_forward_splits_expanding_rolling_and_embargo_enforcement() -> None:
    """Verify expanding/rolling Walk-Forward splits and strict embargo >= 20d gap (D-09, T-01-08)."""
    trade_dates = _generate_trading_dates(date(2023, 1, 3), 500)
    date_to_pos = {d: i for i, d in enumerate(trade_dates)}

    exp_folds = generate_walk_forward_splits(
        trade_dates,
        mode="expanding",
        initial_train_days=252,
        val_days=60,
        step_days=60,
        embargo_days=20,
        max_horizon=20,
    )
    assert exp_folds == generate_walk_forward_splits(
        trade_dates,
        mode="expanding",
        initial_train_days=252,
        val_days=60,
        step_days=60,
        embargo_days=20,
        max_horizon=20,
    )
    assert len(exp_folds) >= 3
    for idx, fold in enumerate(exp_folds):
        assert isinstance(fold, WalkForwardFold)
        assert fold.fold_id == idx
        assert fold.mode == "expanding"
        assert fold.train_start == trade_dates[0]
        assert fold.embargo_days == 20
        assert fold.val_days == 60
        train_end_pos = date_to_pos[fold.train_end]
        emb_start_pos = date_to_pos[fold.embargo_start]
        emb_end_pos = date_to_pos[fold.embargo_end]
        val_start_pos = date_to_pos[fold.val_start]
        val_end_pos = date_to_pos[fold.val_end]
        assert emb_start_pos == train_end_pos + 1
        assert emb_end_pos == train_end_pos + 20
        assert val_start_pos - train_end_pos > 20
        assert val_end_pos - val_start_pos + 1 == 60
    assert exp_folds[1].train_days > exp_folds[0].train_days

    roll_folds = generate_walk_forward_splits(
        trade_dates,
        mode="rolling",
        initial_train_days=252,
        rolling_train_days=180,
        val_days=60,
        step_days=60,
        embargo_days=20,
        max_horizon=20,
    )
    assert len(roll_folds) >= 3
    for fold in roll_folds:
        assert fold.mode == "rolling"
        assert fold.train_days == 180
        assert date_to_pos[fold.val_start] - date_to_pos[fold.train_end] > 20
    assert roll_folds[1].train_start > roll_folds[0].train_start

    with pytest.raises(ValueError, match="embargo_days"):
        generate_walk_forward_splits(trade_dates, embargo_days=19, max_horizon=20)

    with pytest.raises(ValueError, match="Unsupported split mode"):
        generate_walk_forward_splits(trade_dates, mode="random")

    # min_date filters out warmup dates before constructing folds
    cutoff = trade_dates[100]
    filtered_folds = generate_walk_forward_splits(
        trade_dates,
        mode="expanding",
        initial_train_days=252,
        val_days=60,
        step_days=60,
        embargo_days=20,
        max_horizon=20,
        min_date=cutoff,
    )
    assert len(filtered_folds) >= 1
    assert filtered_folds[0].train_start == cutoff
    assert all(f.train_start >= cutoff for f in filtered_folds)


def test_walk_forward_splits_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Verify atomic JSON persistence and round-trip loading of Walk-Forward splits (D-09, D-10)."""
    trade_dates = _generate_trading_dates(date(2023, 1, 3), 420)
    folds = generate_walk_forward_splits(trade_dates, mode="expanding", embargo_days=20)
    out_path = tmp_path / "splits" / "walk_forward_splits.json"

    written = save_walk_forward_splits(folds, out_path, metadata={"source": "unit_test"})
    assert written == out_path
    assert out_path.exists()
    assert list(out_path.parent.glob("*.tmp")) == []

    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["fold_count"] == len(folds)
    assert raw["metadata"] == {"source": "unit_test"}

    reloaded = load_walk_forward_splits(out_path)
    assert reloaded == folds


def test_compute_liquidity_eda_summary_empirical_tiers() -> None:
    """Verify empirical 60-day SBL active-day quantiles by market/asset_type and data-driven tiers."""
    trade_dates = _generate_trading_dates(date(2024, 1, 2), 70)
    specs = [
        ("2330", "TWSE", "stock", 58),
        ("0050", "TWSE", "ETF", 50),
        ("6488", "TPEx", "stock", 30),
        ("00679B", "TPEx", "ETF", 22),
        ("2454", "TWSE", "stock", 8),
        ("5347", "TPEx", "stock", 2),
    ]
    rows: list[dict[str, object]] = []
    for sym, mkt, atype, active_days in specs:
        for idx, dt in enumerate(trade_dates):
            # Place active days in the trailing 60-day window (indices 10..69)
            has_trade = 1 if (idx >= 70 - active_days) else 0
            rows.append(
                {
                    "trade_date": dt,
                    "symbol": sym,
                    "market": mkt,
                    "asset_type": atype,
                    "sbl_has_trade": has_trade,
                }
            )
    feature_df = pd.DataFrame(rows)

    summary = compute_liquidity_eda_summary(feature_df)
    assert summary["window_days"] == 60
    assert summary["symbol_count"] == 6
    for q_key in ("p10", "p25", "p50", "p75", "p90"):
        assert q_key in summary["overall"]
        assert q_key in summary["by_market"]["TWSE"]
        assert q_key in summary["by_market"]["TPEx"]
        assert q_key in summary["by_asset_type"]["stock"]
        assert q_key in summary["by_asset_type"]["ETF"]

    assert summary["symbol_tiers"]["2330"] == "active"
    assert summary["symbol_tiers"]["0050"] == "active"
    assert summary["symbol_tiers"]["6488"] == "moderate"
    assert summary["symbol_tiers"]["00679B"] == "moderate"
    assert summary["symbol_tiers"]["2454"] == "illiquid"
    assert summary["symbol_tiers"]["5347"] == "illiquid"
    assert sum(summary["tier_counts"].values()) == 6


def _seed_offline_pipeline_cache(
    tmp_path: Path, trade_dates: list[str]
) -> PipelineConfig:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    cfg = PipelineConfig(
        raw_cache_dir=raw_dir,
        processed_dir=proc_dir,
        embargo_days=20,
    )
    dummy_cache = raw_dir / "sbl" / "twse" / "seed.json"
    dummy_cache.parent.mkdir(parents=True, exist_ok=True)
    dummy_cache.write_text("{}", encoding="utf-8")

    sym_frames = [
        _make_symbol_frame("2330", trade_dates, market="TWSE", asset_type="stock", base_close=900.0, base_rate=1.8),
        _make_symbol_frame("0050", trade_dates, market="TWSE", asset_type="ETF", base_close=180.0, base_rate=0.7),
        _make_symbol_frame("6488", trade_dates, market="TPEx", asset_type="stock", base_close=420.0, base_rate=3.1),
    ]
    panel = pd.concat(sym_frames, ignore_index=True)

    sbl_only = panel[panel["trade_count"] > 0][
        ["trade_date", "symbol", "market", "asset_type", "vwap_rate", "max_rate", "total_shares", "trade_count"]
    ].copy()
    sbl_only["min_rate"] = sbl_only["vwap_rate"] - 0.1
    sbl_only["median_rate"] = sbl_only["vwap_rate"]
    sbl_only["p75_rate"] = sbl_only["vwap_rate"] + 0.1
    sbl_only["p90_rate"] = sbl_only["max_rate"]
    sbl_only["has_rate_outlier"] = False
    sbl_only["source_cache_path"] = str(dummy_cache)
    atomic_write_parquet(proc_dir / "sbl_daily.parquet", sbl_only)

    ohlcv = panel[["trade_date", "symbol", "open", "high", "low", "close", "volume"]].copy()
    atomic_write_parquet(proc_dir / "ohlcv.parquet", ohlcv)

    stock_margin = panel[["trade_date", "symbol", "margin_balance"]].copy()
    stock_margin["short_sale_balance"] = 500.0
    stock_margin["data_source"] = "finmind"
    atomic_write_parquet(proc_dir / "stock_margin.parquet", stock_margin)

    market_margin = (
        panel[["trade_date", "market_margin_balance_bn"]]
        .drop_duplicates(subset=["trade_date"])
        .reset_index(drop=True)
    )
    market_margin["data_source"] = "finmind"
    atomic_write_parquet(proc_dir / "market_margin.parquet", market_margin)
    return cfg


def test_run_full_pipeline_offline_end_to_end_and_leakage_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full offline pipeline materializes all Parquet/JSON artifacts and aborts on leakage failure."""
    trade_dates = _generate_trading_dates(date(2024, 1, 2), 120)
    cfg = _seed_offline_pipeline_cache(tmp_path, trade_dates)

    summary = run_full_pipeline(
        trade_dates[0],
        trade_dates[-1],
        cfg,
        split_mode="expanding",
        offline_cache_only=True,
        initial_train_days=60,
        val_days=20,
        step_days=20,
    )

    assert summary["leakage_audit_passed"] is True
    assert summary["row_counts"]["symbols"] == 3
    assert summary["row_counts"]["walk_forward_folds"] >= 2

    expected_files = (
        "sbl_daily_clean.parquet",
        "features_targets.parquet",
        "walk_forward_splits.json",
        "data_quality_report.json",
        "leakage_audit_report.json",
        "liquidity_eda_summary.json",
        "dataset_schema_summary.json",
    )
    for fname in expected_files:
        assert (cfg.processed_dir / fname).is_file(), f"Missing artifact: {fname}"

    ft_df = pd.read_parquet(cfg.processed_dir / "features_targets.parquet")
    assert set(list_feature_columns(cfg.lookback_windows)).issubset(set(ft_df.columns))
    assert set(list_target_columns(cfg.horizons)).issubset(set(ft_df.columns))

    folds = load_walk_forward_splits(cfg.processed_dir / "walk_forward_splits.json")
    assert len(folds) == summary["row_counts"]["walk_forward_folds"]

    # Verify pipeline aborts and refuses to write features_targets.parquet when leakage audit fails
    fail_dir = tmp_path / "fail_case"
    fail_cfg = _seed_offline_pipeline_cache(fail_dir, trade_dates)

    def _failing_audit(*_args: object, **_kwargs: object) -> LeakageAuditResult:
        return LeakageAuditResult(
            passed=False,
            checked_cutoffs=[trade_dates[40]],
            leaking_columns=["synthetic_leak"],
            zero_fill_target_violations={"1d": 0},
            details={"reason": "injected failure"},
        )

    monkeypatch.setattr("sbl_calc.pipeline.run_leakage_audit", _failing_audit)
    with pytest.raises(RuntimeError, match="Zero-leakage audit failed"):
        run_full_pipeline(
            trade_dates[0],
            trade_dates[-1],
            fail_cfg,
            offline_cache_only=True,
            initial_train_days=60,
            val_days=20,
            step_days=20,
        )
    assert (fail_cfg.processed_dir / "leakage_audit_report.json").is_file()
    assert not (fail_cfg.processed_dir / "features_targets.parquet").exists()

    # CLI main() must return non-zero when leakage audit fails
    rc = pipeline_main(
        [
            "--start-date",
            trade_dates[0],
            "--end-date",
            trade_dates[-1],
            "--offline-cache-only",
            "--raw-cache-dir",
            str(fail_cfg.raw_cache_dir),
            "--output-dir",
            str(fail_cfg.processed_dir),
        ]
    )
    assert rc != 0


def test_pipeline_cli_help_and_arg_parser() -> None:
    """Verify python -m sbl_calc.pipeline --help exits 0 and exposes all documented flags."""
    proc = subprocess.run(
        [sys.executable, "-m", "sbl_calc.pipeline", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in (
        "--start-date",
        "--end-date",
        "--split-mode",
        "--rolling-train-days",
        "--embargo-days",
        "--symbols",
        "--offline-cache-only",
        "--output-dir",
    ):
        assert flag in proc.stdout

    parser = build_arg_parser()
    parsed = parser.parse_args(
        [
            "--start-date",
            "2024-01-02",
            "--end-date",
            "2024-12-31",
            "--split-mode",
            "rolling",
            "--rolling-train-days",
            "180",
            "--embargo-days",
            "25",
            "--symbols",
            "2330",
            "0050",
            "--offline-cache-only",
            "--output-dir",
            "out_dir",
        ]
    )
    assert parsed.split_mode == "rolling"
    assert parsed.rolling_train_days == 180
    assert parsed.embargo_days == 25
    assert parsed.symbols == ["2330", "0050"]
    assert parsed.offline_cache_only is True

