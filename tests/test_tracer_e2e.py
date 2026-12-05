"""End-to-end verification of the single-symbol (2330) Phase 1 tracer slice."""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sbl_calc.cache import (
    CacheCheckpointLedger,
    atomic_write_json,
    atomic_write_parquet,
    validate_date_key,
    validate_symbol_key,
)
from sbl_calc.config import PipelineConfig
from sbl_calc.data.market_fetcher import (
    finmind_market_margin_cache_path,
    finmind_stock_margin_cache_path,
    yahoo_chart_cache_path,
)
from sbl_calc.data.sbl_fetcher import (
    SHARES_PER_LOT,
    sbl_twse_cache_path,
)
from sbl_calc.features.builder import build_symbol_features
from sbl_calc.pipeline import run_tracer_slice


def _generate_trading_dates(start: date, count: int) -> list[str]:
    """Generate `count` weekday ISO dates starting at or after `start`."""
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _to_roc_date(iso_date: str) -> str:
    y, m, d = (int(part) for part in iso_date.split("-"))
    return f"{y - 1911}年{m:02d}月{d:02d}日"


def _seed_fixture_cache(
    raw_cache_dir: Path,
    symbol: str,
    trade_dates: list[str],
) -> dict[str, Any]:
    """Populate deterministic Yahoo, TWSE SBL, and FinMind cached JSON fixtures."""
    tz_taipei = timezone(timedelta(hours=8))
    timestamps: list[int] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    volumes: list[int] = []

    stock_margin_rows: list[dict[str, Any]] = []
    market_margin_rows: list[dict[str, Any]] = []

    base_close = 950.0
    for idx, dt in enumerate(trade_dates):
        dt_obj = datetime.strptime(dt, "%Y-%m-%d").replace(
            hour=9, minute=0, tzinfo=tz_taipei
        )
        timestamps.append(int(dt_obj.timestamp()))
        cl = round(base_close + idx * 1.5 + ((-1) ** idx) * 2.0, 2)
        op = round(cl - 1.5, 2)
        hi = round(max(op, cl) + 4.0, 2)
        lo = round(min(op, cl) - 3.5, 2)
        vol = 25_000_000 + idx * 100_000

        opens.append(op)
        highs.append(hi)
        lows.append(lo)
        closes.append(cl)
        volumes.append(vol)

        stock_margin_rows.append(
            {
                "date": dt,
                "stock_id": symbol,
                "MarginPurchaseTodayBalance": 30_000 + idx * 50,
                "ShortSaleTodayBalance": 1_200 + idx * 5,
            }
        )
        market_margin_rows.append(
            {
                "date": dt,
                "name": "MarginPurchaseMoney",
                "TodayBalance": int((3100.0 + idx * 4.5) * 1e8),
            }
        )

    yahoo_payload = {
        "meta": {"symbol": f"{symbol}.TW", "gmtoffset": 28800},
        "timestamp": timestamps,
        "indicators": {
            "quote": [
                {
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": volumes,
                }
            ]
        },
    }
    atomic_write_json(
        yahoo_chart_cache_path(raw_cache_dir, symbol, interval="1d", rng="5y"),
        yahoo_payload,
    )
    atomic_write_json(
        finmind_stock_margin_cache_path(raw_cache_dir, symbol),
        {"status": 200, "msg": "success", "data": stock_margin_rows},
    )
    atomic_write_json(
        finmind_market_margin_cache_path(raw_cache_dir),
        {"status": 200, "msg": "success", "data": market_margin_rows},
    )

    # Seed TWSE SBL daily payloads:
    # - Active trades on indices 0..14 (except index 5 = zero-trade)
    # - Consecutive zero-trade stretch on indices 15..39 (25 days -> ensures zero-fill for H=1,3,5,20)
    # - Active trades on indices 40..59 (with a rate outlier on index 45: 25.0%)
    multi_trade_date = trade_dates[2]
    outlier_date = trade_dates[45]
    for idx, dt in enumerate(trade_dates):
        roc_dt = _to_roc_date(dt)
        rows: list[list[str]] = []
        if idx == 2:
            # Known multi-trade day to verify exact weighted VWAP & percentiles
            rows = [
                [roc_dt, f"{symbol} 台積電", "競價", "10", "1.00"],
                [roc_dt, f"{symbol} 台積電", "競價", "30", "2.00"],
                [roc_dt, f"{symbol} 台積電", "競價", "10", "3.00"],
                [roc_dt, f"{symbol} 台積電", "議借", "50", "4.00"],
            ]
        elif idx == 45:
            # Rate outlier > 20.0% must be preserved raw with outlier flag (D-03)
            rows = [
                [roc_dt, f"{symbol} 台積電", "競價", "5", "25.00"],
                [roc_dt, f"{symbol} 台積電", "競價", "15", "2.50"],
            ]
        elif (0 <= idx <= 14 and idx != 5) or idx >= 40:
            base_rate = 1.25 + (idx % 5) * 0.25
            rows = [
                [roc_dt, f"{symbol} 台積電", "競價", "20", f"{base_rate:.2f}"],
                [roc_dt, f"{symbol} 台積電", "競價", "10", f"{base_rate + 0.50:.2f}"],
            ]

        payload = {
            "stat": "OK" if rows else "很抱歉，沒有符合條件的資料!",
            "data": rows,
        }
        atomic_write_json(
            sbl_twse_cache_path(raw_cache_dir, dt, stock_no=symbol),
            payload,
        )

    return {
        "multi_trade_date": multi_trade_date,
        "outlier_date": outlier_date,
    }


def test_tracer_slice_e2e_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full 2330 tracer slice offline from cached payloads to Parquet/JSON."""
    trade_dates = _generate_trading_dates(date(2025, 1, 2), 60)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    meta = _seed_fixture_cache(raw_dir, "2330", trade_dates)

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call attempted despite complete disk cache")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    cfg = PipelineConfig(
        raw_cache_dir=raw_dir,
        processed_dir=processed_dir,
        request_delay_sec=0.0,
    )
    summary = run_tracer_slice("2330", trade_dates[0], trade_dates[-1], cfg)

    parquet_path = Path(summary["parquet_path"])
    summary_path = Path(summary["summary_path"])
    assert parquet_path.exists()
    assert summary_path.exists()
    assert list(processed_dir.glob("*.tmp")) == []
    assert list(raw_dir.rglob("*.tmp")) == []

    persisted_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted_summary["symbol"] == "2330"
    assert persisted_summary["row_count"] == 60
    assert persisted_summary["sbl_active_days"] == 34
    assert persisted_summary["sbl_zero_trade_days"] == 26
    assert persisted_summary["outlier_days"] == 1

    df = pd.read_parquet(parquet_path)
    assert len(df) == 60

    required_cols = {
        "trade_date",
        "symbol",
        "market",
        "asset_type",
        "vwap_rate",
        "max_rate",
        "min_rate",
        "median_rate",
        "p75_rate",
        "p90_rate",
        "total_shares",
        "trade_count",
        "has_rate_outlier",
        "days_since_last_trade",
        "last_valid_vwap_rate",
        "target_max_rate_1",
        "target_vwap_rate_1",
        "target_has_fill_1",
        "target_total_shares_1",
    }
    assert required_cols.issubset(set(df.columns))

    # Verify exact daily aggregation on multi-trade fixture day (D-02)
    mt_row = df.loc[df["trade_date"] == meta["multi_trade_date"]].iloc[0]
    # Rates [1.0, 2.0, 3.0, 4.0] with lots [10, 30, 10, 50] -> weighted avg = 3.0
    assert mt_row["vwap_rate"] == pytest.approx(3.0)
    assert mt_row["max_rate"] == pytest.approx(4.0)
    assert mt_row["min_rate"] == pytest.approx(1.0)
    assert mt_row["median_rate"] == pytest.approx(2.5)
    assert mt_row["p75_rate"] == pytest.approx(3.25)
    assert mt_row["p90_rate"] == pytest.approx(3.7)
    assert int(mt_row["total_shares"]) == 100 * SHARES_PER_LOT
    assert int(mt_row["trade_count"]) == 4

    # Verify outlier rate is preserved raw and flagged (D-03)
    out_row = df.loc[df["trade_date"] == meta["outlier_date"]].iloc[0]
    assert out_row["max_rate"] == pytest.approx(25.0)
    assert bool(out_row["has_rate_outlier"]) is True

    # Verify zero-trade days keep NaN rates (D-01, D-05)
    zero_trade_rows = df.loc[df["trade_count"] == 0]
    assert len(zero_trade_rows) == 26
    assert zero_trade_rows["vwap_rate"].isna().all()
    assert zero_trade_rows["max_rate"].isna().all()
    assert (zero_trade_rows["total_shares"] == 0).all()

    # Verify target NaN preservation when target_has_fill_H == 0 for all horizons (D-04, D-05)
    for h in cfg.horizons:
        fill_col = f"target_has_fill_{h}"
        max_col = f"target_max_rate_{h}"
        vwap_col = f"target_vwap_rate_{h}"
        shares_col = f"target_total_shares_{h}"

        no_fill = df.loc[df[fill_col] == 0.0]
        has_fill = df.loc[df[fill_col] == 1.0]
        assert len(no_fill) > 0, f"Expected at least one zero-fill row for H={h}"
        assert len(has_fill) > 0, f"Expected at least one filled row for H={h}"
        assert no_fill[max_col].isna().all()
        assert no_fill[vwap_col].isna().all()
        assert (no_fill[shares_col] == 0.0).all()
        assert (df[max_col] == 0.0).sum() == 0
        assert (df[vwap_col] == 0.0).sum() == 0
        assert has_fill[max_col].notna().all()
        assert has_fill[vwap_col].notna().all()
        assert (has_fill[shares_col] > 0.0).all()

    # Verify embargoed chronological split enforces > 20 trading days gap (D-09)
    split = summary["split"]
    assert (split["val_start_idx"] - split["train_end_idx"]) > 20
    assert split["gap_trading_days"] >= 20
    assert split["train_end_date"] < split["val_start_date"]


def test_zero_leakage_causality(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Perturbing any rows > t must not alter any feature value at rows <= t (D-07, T-01-03)."""
    trade_dates = _generate_trading_dates(date(2025, 1, 2), 60)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _seed_fixture_cache(raw_dir, "2330", trade_dates)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Unexpected network call")),
    )

    cfg = PipelineConfig(
        raw_cache_dir=raw_dir,
        processed_dir=processed_dir,
        request_delay_sec=0.0,
    )
    summary = run_tracer_slice("2330", trade_dates[0], trade_dates[-1], cfg)
    full_df = pd.read_parquet(summary["parquet_path"])

    raw_input_cols = [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "market",
        "asset_type",
        "vwap_rate",
        "max_rate",
        "min_rate",
        "median_rate",
        "p75_rate",
        "p90_rate",
        "total_shares",
        "trade_count",
        "has_rate_outlier",
        "margin_balance",
        "short_sale_balance",
        "market_margin_balance_bn",
    ]
    base_aligned = full_df[raw_input_cols].copy()
    baseline_features = build_symbol_features(base_aligned, cfg.lookback_windows)

    cutoff_idx = 25
    perturbed = base_aligned.copy()
    future_mask = perturbed.index > cutoff_idx
    perturbed.loc[future_mask, "close"] = 99999.0
    perturbed.loc[future_mask, "high"] = 100500.0
    perturbed.loc[future_mask, "low"] = 99000.0
    perturbed.loc[future_mask, "volume"] = 999_999_999
    perturbed.loc[future_mask, "vwap_rate"] = 19.5
    perturbed.loc[future_mask, "max_rate"] = 19.9
    perturbed.loc[future_mask, "total_shares"] = 50_000_000
    perturbed.loc[future_mask, "trade_count"] = 99
    perturbed.loc[future_mask, "margin_balance"] = 888_888.0
    perturbed.loc[future_mask, "market_margin_balance_bn"] = 9999.0
    # Also attach bogus target column to ensure build_symbol_features strips targets
    perturbed["target_max_rate_1"] = 18.0

    perturbed_features = build_symbol_features(perturbed, cfg.lookback_windows)

    assert "target_max_rate_1" not in perturbed_features.columns
    pd.testing.assert_frame_equal(
        baseline_features.iloc[: cutoff_idx + 1].reset_index(drop=True),
        perturbed_features.iloc[: cutoff_idx + 1].reset_index(drop=True),
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_atomic_cache_and_key_validation(tmp_path: Path) -> None:
    """Verify atomic JSON/Parquet writes, checkpoint ledger, and path-traversal rejection (T-01-01)."""
    with pytest.raises(ValueError):
        validate_symbol_key("../2330")
    with pytest.raises(ValueError):
        validate_symbol_key("2330/etc")
    with pytest.raises(ValueError):
        validate_date_key("2025-13-45")

    json_path = tmp_path / "nested" / "sample.json"
    atomic_write_json(json_path, {"ok": True, "symbol": "2330"})
    assert json_path.exists()
    assert list(json_path.parent.glob("*.tmp")) == []

    parquet_path = tmp_path / "nested" / "sample.parquet"
    sample_df = pd.DataFrame({"a": [1, 2], "b": [1.5, np.nan]})
    atomic_write_parquet(parquet_path, sample_df)
    assert parquet_path.exists()
    assert list(parquet_path.parent.glob("*.tmp")) == []
    loaded = pd.read_parquet(parquet_path)
    pd.testing.assert_frame_equal(loaded, sample_df)

    ledger = CacheCheckpointLedger(tmp_path / "ledger.json")
    ledger.mark_completed("2025-01-02", {"rows": 10})
    ledger.mark_failed("2025-01-03", "HTTP 503")
    reloaded = CacheCheckpointLedger(tmp_path / "ledger.json")
    assert reloaded.is_completed("2025-01-02") is True
    assert reloaded.is_completed("2025-01-03") is False
    assert reloaded.summary() == {"total": 2, "completed": 1, "failed": 1}


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_SMOKE") != "1",
    reason="Set RUN_LIVE_SMOKE=1 to run live network smoke test against TWSE/Yahoo/FinMind",
)
def test_tracer_slice_live_smoke(tmp_path: Path) -> None:
    """Optional live-endpoint smoke test for symbol 2330."""
    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        request_delay_sec=0.35,
    )
    summary = run_tracer_slice("2330", "2025-01-02", "2025-03-31", cfg)
    assert summary["row_count"] > 25
    assert Path(summary["parquet_path"]).exists()
