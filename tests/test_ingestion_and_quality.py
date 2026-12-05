"""Automated tests for Plan 01-02: TWSE/TPEx SBL ingestion, market fetchers, concurrency, and quality gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sbl_calc.cache import CacheCheckpointLedger
from sbl_calc.config import PipelineConfig
from sbl_calc.data import sbl_fetcher
from sbl_calc.data.sbl_fetcher import (
    RAW_SBL_COLUMNS,
    aggregate_sbl_daily,
    backfill_sbl_range,
    classify_asset_type,
    fetch_sbl_day_tpex,
    fetch_sbl_day_twse,
    parse_tpex_sbl_payload,
    parse_twse_sbl_payload,
)


def test_sbl_classify_asset_type() -> None:
    assert classify_asset_type("0050") == "ETF"
    assert classify_asset_type("00878") == "ETF"
    assert classify_asset_type("00632R") == "ETF"
    assert classify_asset_type("00679B") == "ETF"
    assert classify_asset_type("2330") == "stock"
    assert classify_asset_type("6488") == "stock"


def test_sbl_parse_twse_and_tpex_payloads_canonical_schema() -> None:
    twse_payload: dict[str, Any] = {
        "stat": "OK",
        "data": [
            ["113年05月02日", "2330 台積電", "競價", "10", "2.50"],
            ["2024-05-02", "0050 元大台灣50", "定價", "5", "0.80"],
        ],
    }
    tpex_payload: dict[str, Any] = {
        "tables": [
            {
                "data": [
                    ["113/05/02", "6488 環球晶", "議借", "8", "4.25"],
                    ["113/05/02", "00679B 元大美債20年", "競價", "12", "0.45"],
                ]
            }
        ]
    }

    twse_df = parse_twse_sbl_payload(
        twse_payload, "2024-05-02", "data/raw/sbl/twse/2024-05-02.json"
    )
    tpex_df = parse_tpex_sbl_payload(
        tpex_payload, "2024-05-02", "data/raw/sbl/tpex/2024-05-02.json"
    )

    assert list(twse_df.columns) == list(RAW_SBL_COLUMNS)
    assert list(tpex_df.columns) == list(RAW_SBL_COLUMNS)
    assert set(twse_df["market"]) == {"TWSE"}
    assert set(tpex_df["market"]) == {"TPEx"}
    assert dict(zip(twse_df["symbol"], twse_df["asset_type"])) == {
        "2330": "stock",
        "0050": "ETF",
    }
    assert dict(zip(tpex_df["symbol"], tpex_df["asset_type"])) == {
        "6488": "stock",
        "00679B": "ETF",
    }
    assert list(twse_df["trade_date"]) == ["2024-05-02", "2024-05-02"]
    assert list(tpex_df["trade_date"]) == ["2024-05-02", "2024-05-02"]
    assert list(twse_df["shares"]) == [10_000, 5_000]
    assert list(tpex_df["shares"]) == [8_000, 12_000]
    assert list(twse_df["source_cache_path"]) == [
        "data/raw/sbl/twse/2024-05-02.json",
        "data/raw/sbl/twse/2024-05-02.json",
    ]
    assert list(tpex_df["source_cache_path"]) == [
        "data/raw/sbl/tpex/2024-05-02.json",
        "data/raw/sbl/tpex/2024-05-02.json",
    ]


def test_sbl_aggregate_daily_distribution_and_no_synthetic_zero_days() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "rate_pct": 1.0,
                "shares": 10_000,
                "rate_outlier_flag": False,
                "source_cache_path": "data/raw/sbl/twse/2024-05-02.json",
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "rate_pct": 3.0,
                "shares": 30_000,
                "rate_outlier_flag": False,
                "source_cache_path": "data/raw/sbl/twse/2024-05-02.json",
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "rate_pct": 5.0,
                "shares": 10_000,
                "rate_outlier_flag": False,
                "source_cache_path": "data/raw/sbl/twse/2024-05-02.json",
            },
            {
                "trade_date": "2024-05-03",
                "symbol": "6488",
                "market": "TPEx",
                "asset_type": "stock",
                "rate_pct": 4.0,
                "shares": 5_000,
                "rate_outlier_flag": False,
                "source_cache_path": "data/raw/sbl/tpex/2024-05-03.json",
            },
        ]
    )

    daily = aggregate_sbl_daily(raw_df)
    assert len(daily) == 2
    assert not ((daily["trade_date"] == "2024-05-03") & (daily["symbol"] == "2330")).any()

    row_2330 = daily[(daily["trade_date"] == "2024-05-02") & (daily["symbol"] == "2330")].iloc[0]
    expected_vwap = (1.0 * 10_000 + 3.0 * 30_000 + 5.0 * 10_000) / 50_000
    assert row_2330["vwap_rate"] == pytest.approx(expected_vwap)
    assert row_2330["min_rate"] == pytest.approx(1.0)
    assert row_2330["max_rate"] == pytest.approx(5.0)
    assert row_2330["median_rate"] == pytest.approx(3.0)
    assert row_2330["p75_rate"] == pytest.approx(np.percentile([1.0, 3.0, 5.0], 75))
    assert row_2330["p90_rate"] == pytest.approx(np.percentile([1.0, 3.0, 5.0], 90))
    assert int(row_2330["total_shares"]) == 50_000
    assert int(row_2330["trade_count"]) == 3
    assert row_2330["source_cache_path"] == "data/raw/sbl/twse/2024-05-02.json"


def test_sbl_backfill_range_resumes_without_duplicate_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        request_delay_sec=0.0,
        max_retries=2,
    )

    http_calls: list[str] = []
    fail_state = {"should_fail_tpex_day2": True}

    def fake_http_get(url: str, **kwargs: Any) -> dict[str, Any]:
        http_calls.append(url)
        if "twse.com.tw" in url:
            if "20240502" in url:
                return {"stat": "OK", "data": [["113年05月02日", "2330 台積電", "競價", "5", "2.00"]]}
            return {"stat": "OK", "data": [["113年05月03日", "0050 元大台灣50", "競價", "3", "1.10"]]}
        if "113/05/03" in url and fail_state["should_fail_tpex_day2"]:
            raise RuntimeError("Simulated mid-run network interruption")
        if "113/05/02" in url:
            return {"tables": [{"data": [["113/05/02", "6488 環球晶", "議借", "4", "3.50"]]}]}
        return {"tables": [{"data": [["113/05/03", "00679B 元大美債20年", "競價", "6", "0.60"]]}]}

    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", fake_http_get)

    # Run 1: interrupted mid-range on TPEx 2024-05-03
    with pytest.raises(RuntimeError, match="Simulated mid-run network interruption"):
        backfill_sbl_range("2024-05-02", "2024-05-03", cfg)

    calls_after_run1 = list(http_calls)
    assert len(calls_after_run1) == 4  # TWSE 05-02, TPEx 05-02, TWSE 05-03, TPEx 05-03 (failed)

    ledger = CacheCheckpointLedger(cfg.raw_cache_dir / "sbl" / "checkpoint_ledger.json")
    assert ledger.is_completed("TWSE:2024-05-02")
    assert ledger.is_completed("TPEx:2024-05-02")
    assert ledger.is_completed("TWSE:2024-05-03")
    assert not ledger.is_completed("TPEx:2024-05-03")

    # Run 2: resume cleanly; only the single incomplete key (TPEx 2024-05-03) hits the network
    fail_state["should_fail_tpex_day2"] = False
    daily_df = backfill_sbl_range("2024-05-02", "2024-05-03", cfg)

    assert len(http_calls) == len(calls_after_run1) + 1
    assert "113/05/03" in http_calls[-1]
    assert set(daily_df["market"]) == {"TWSE", "TPEx"}
    assert set(daily_df["symbol"]) == {"2330", "0050", "6488", "00679B"}
    assert (cfg.processed_dir / "sbl_daily.parquet").exists()

    # Run 3: full cache hit -> zero network calls
    calls_before_run3 = len(http_calls)
    daily_df_cached = backfill_sbl_range("2024-05-02", "2024-05-03", cfg)
    assert len(http_calls) == calls_before_run3
    assert len(daily_df_cached) == len(daily_df)


def test_market_yahoo_hint_avoids_404_probe_and_caches_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbl_calc.data import market_fetcher
    from sbl_calc.data.market_fetcher import fetch_yahoo_daily_bars

    calls: list[str] = []

    def fake_yahoo_http(url: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(url)
        assert "6488.TWO" in url
        return {
            "chart": {
                "result": [
                    {
                        "meta": {"gmtoffset": 28800},
                        "timestamp": [1714608000, 1714694400],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [500.0, 505.0],
                                    "high": [510.0, 515.0],
                                    "low": [495.0, 500.0],
                                    "close": [504.0, 512.0],
                                    "volume": [1200000, 1500000],
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }

    monkeypatch.setattr(market_fetcher, "_http_get_json_with_retry", fake_yahoo_http)
    monkeypatch.setattr(market_fetcher, "_resolved_yahoo", {})

    df = fetch_yahoo_daily_bars(
        "6488",
        tmp_path,
        market="TPEx",
        start_date="2024-05-02",
        end_date="2024-05-03",
        delay_sec=0.0,
    )
    assert len(calls) == 1
    assert len(df) == 2
    assert list(df["symbol"]) == ["6488", "6488"]
    assert list(df["close"]) == [504.0, 512.0]

    # Second call reads from disk cache with zero network calls
    df_cached = fetch_yahoo_daily_bars(
        "6488",
        tmp_path,
        market="TPEx",
        start_date="2024-05-02",
        end_date="2024-05-03",
        delay_sec=0.0,
    )
    assert len(calls) == 1
    assert len(df_cached) == 2


def test_margin_fetch_with_fallback_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbl_calc.data import market_fetcher
    from sbl_calc.data.market_fetcher import fetch_margin_with_fallback
    from sbl_calc.data.sbl_fetcher import UpstreamError

    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        request_delay_sec=0.0,
        max_retries=1,
    )

    finmind_urls: list[str] = []

    def fake_http(url: str, **kwargs: Any) -> dict[str, Any]:
        if "finmindtrade.com" in url:
            finmind_urls.append(url)
            if "data_id=2330" in url:
                raise UpstreamError(429, "FinMind rate limit")
            if "data_id=6488" in url:
                return {"status": 200, "data": []}
            return {
                "status": 200,
                "data": [
                    {
                        "date": "2024-05-02",
                        "MarginPurchaseTodayBalance": 1200,
                        "ShortSaleTodayBalance": 80,
                    }
                ],
            }
        if "twse.com.tw" in url:
            return {
                "stat": "OK",
                "tables": [
                    {
                        "data": [
                            [
                                "2330",
                                "台積電",
                                "100",
                                "50",
                                "0",
                                "15000",
                                "15050",
                                "100000",
                                "10",
                                "5",
                                "0",
                                "300",
                                "305",
                            ]
                        ]
                    }
                ],
            }
        if "tpex.org.tw" in url:
            return {
                "tables": [
                    {
                        "data": [
                            [
                                "6488",
                                "環球晶",
                                "2000",
                                "100",
                                "50",
                                "0",
                                "2050",
                                "0",
                                "10000",
                                "0",
                                "120",
                                "10",
                                "5",
                                "0",
                                "125",
                            ]
                        ]
                    }
                ]
            }
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(market_fetcher, "_http_get_json_with_retry", fake_http)

    # 1. FinMind 429 -> TWSE fallback
    df_twse = fetch_margin_with_fallback("2330", "TWSE", "2024-05-02", "2024-05-02", cfg)
    assert not df_twse.empty
    assert set(df_twse["data_source"]) == {"twse_fallback"}
    assert float(df_twse["margin_balance"].iloc[0]) == pytest.approx(15050.0)
    # Verify warm-up start_date extended prior to 2024-05-02
    assert any("start_date=2023-03-29" in u for u in finmind_urls)

    # 2. FinMind empty -> TPEx fallback
    df_tpex = fetch_margin_with_fallback("6488", "TPEx", "2024-05-02", "2024-05-02", cfg)
    assert not df_tpex.empty
    assert set(df_tpex["data_source"]) == {"tpex_fallback"}
    assert float(df_tpex["margin_balance"].iloc[0]) == pytest.approx(2050.0)

    # 3. FinMind success -> finmind provenance
    df_ok = fetch_margin_with_fallback("0050", "TWSE", "2024-05-02", "2024-05-02", cfg)
    assert not df_ok.empty
    assert set(df_ok["data_source"]) == {"finmind"}
    assert float(df_ok["margin_balance"].iloc[0]) == pytest.approx(1200.0)


def test_concurrent_backfill_market_data_atomic_cache_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from concurrent.futures import ThreadPoolExecutor

    from sbl_calc.data import market_fetcher
    from sbl_calc.data.market_fetcher import backfill_market_data

    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        request_delay_sec=0.0,
        max_retries=2,
    )

    def fake_http(url: str, **kwargs: Any) -> dict[str, Any]:
        if "finance.yahoo.com" in url:
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {"gmtoffset": 28800},
                            "timestamp": [1714608000, 1714694400],
                            "indicators": {
                                "quote": [
                                    {
                                        "open": [100.0, 102.0],
                                        "high": [105.0, 106.0],
                                        "low": [99.0, 101.0],
                                        "close": [103.0, 104.0],
                                        "volume": [500000, 600000],
                                    }
                                ]
                            },
                        }
                    ],
                    "error": None,
                }
            }
        if "TaiwanStockTotalMarginPurchaseShortSale" in url:
            return {
                "status": 200,
                "data": [
                    {
                        "date": "2024-05-02",
                        "name": "MarginPurchaseMoney",
                        "TodayBalance": 285000000000,
                    },
                    {
                        "date": "2024-05-03",
                        "name": "MarginPurchaseMoney",
                        "TodayBalance": 286000000000,
                    },
                ],
            }
        return {
            "status": 200,
            "data": [
                {
                    "date": "2024-05-02",
                    "MarginPurchaseTodayBalance": 1000,
                    "ShortSaleTodayBalance": 50,
                },
                {
                    "date": "2024-05-03",
                    "MarginPurchaseTodayBalance": 1050,
                    "ShortSaleTodayBalance": 55,
                },
            ],
        }

    monkeypatch.setattr(market_fetcher, "_http_get_json_with_retry", fake_http)
    monkeypatch.setattr(market_fetcher, "_resolved_yahoo", {})

    universe_df = pd.DataFrame(
        [
            {"symbol": "2330", "market": "TWSE"},
            {"symbol": "0050", "market": "TWSE"},
            {"symbol": "6488", "market": "TPEx"},
            {"symbol": "8069", "market": "TPEx"},
        ]
    )

    # Stress concurrent backfill invocations sharing the same cache directory
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                backfill_market_data,
                universe_df,
                "2024-05-02",
                "2024-05-03",
                cfg,
                max_workers=4,
            )
            for _ in range(3)
        ]
        outputs_list = [f.result() for f in futures]

    outputs = outputs_list[-1]
    assert set(outputs.keys()) >= {"ohlcv", "stock_margin", "market_margin"}
    for path in outputs.values():
        assert path.exists()
        df_read = pd.read_parquet(path)
        assert not df_read.empty

    # Every cached JSON file must be valid non-corrupted JSON
    json_files = list(cfg.raw_cache_dir.rglob("*.json"))
    assert len(json_files) >= 9
    for jf in json_files:
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)

    ledger = CacheCheckpointLedger(cfg.raw_cache_dir / "market" / "checkpoint_ledger.json")
    for sym in ("2330", "0050", "6488", "8069"):
        assert ledger.is_completed(f"ohlcv:{sym}")
        assert ledger.is_completed(f"margin:{sym}")
    assert ledger.is_completed("market_margin")


def test_quality_gate_validate_sbl_records_flags_outliers_without_mutating(
    tmp_path: Path,
) -> None:
    from sbl_calc.data.quality_gate import validate_sbl_records

    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
    )
    cache_file = tmp_path / "raw" / "sbl" / "twse" / "2024-05-02.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text("{}", encoding="utf-8")

    sbl_df = pd.DataFrame(
        [
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 2.5,
                "max_rate": 3.0,
                "min_rate": 2.0,
                "median_rate": 2.5,
                "p75_rate": 2.75,
                "p90_rate": 2.9,
                "total_shares": 10_000,
                "trade_count": 2,
                "source_cache_path": str(cache_file),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "2317",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 25.5,
                "max_rate": 25.5,
                "min_rate": 25.5,
                "median_rate": 25.5,
                "p75_rate": 25.5,
                "p90_rate": 25.5,
                "total_shares": 5_000,
                "trade_count": 1,
                "source_cache_path": str(cache_file),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "0050",
                "market": "TWSE",
                "asset_type": "ETF",
                "vwap_rate": 0.005,
                "max_rate": 0.005,
                "min_rate": 0.005,
                "median_rate": 0.005,
                "p75_rate": 0.005,
                "p90_rate": 0.005,
                "total_shares": 2_000,
                "trade_count": 1,
                "source_cache_path": str(cache_file),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "6488",
                "market": "TPEx",
                "asset_type": "stock",
                "vwap_rate": 3.0,
                "max_rate": 3.0,
                "min_rate": 3.0,
                "median_rate": 3.0,
                "p75_rate": 3.0,
                "p90_rate": 3.0,
                "total_shares": 0,
                "trade_count": 1,
                "source_cache_path": str(cache_file),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "8069",
                "market": "TPEx",
                "asset_type": "stock",
                "vwap_rate": float("nan"),
                "max_rate": float("nan"),
                "min_rate": float("nan"),
                "median_rate": float("nan"),
                "p75_rate": float("nan"),
                "p90_rate": float("nan"),
                "total_shares": 1_000,
                "trade_count": 1,
                "source_cache_path": str(cache_file),
            },
        ]
    )

    validated, audit = validate_sbl_records(sbl_df, cfg)
    assert len(validated) == 3
    assert audit["dropped_non_positive_shares"] == 1
    assert audit["dropped_non_finite"] == 1
    assert audit["out_of_bounds_rate_count"] == 2
    assert audit["outlier_rate_count"] >= 2

    # Extreme rate outliers are flagged and raw values are never silently overwritten
    row_high = validated[validated["symbol"] == "2317"].iloc[0]
    assert bool(row_high["is_rate_out_of_bounds"]) is True
    assert bool(row_high["is_rate_outlier"]) is True
    assert float(row_high["vwap_rate"]) == pytest.approx(25.5)

    row_low = validated[validated["symbol"] == "0050"].iloc[0]
    assert bool(row_low["is_rate_out_of_bounds"]) is True
    assert bool(row_low["is_rate_outlier"]) is True
    assert float(row_low["vwap_rate"]) == pytest.approx(0.005)

    row_ok = validated[validated["symbol"] == "2330"].iloc[0]
    assert bool(row_ok["is_rate_out_of_bounds"]) is False


def test_quality_gate_trading_calendar_and_alignment() -> None:
    from sbl_calc.data.quality_gate import (
        align_to_trading_calendar,
        build_taiwan_trading_calendar,
    )

    ohlcv_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "symbol": "2330", "open": 780.0, "high": 790.0, "low": 775.0, "close": 785.0, "volume": 10000},
            {"trade_date": "2024-05-03", "symbol": "2330", "open": 786.0, "high": 795.0, "low": 782.0, "close": 792.0, "volume": 12000},
        ]
    )
    calendar = build_taiwan_trading_calendar(ohlcv_df, market_index_dates=["2024-05-02", "2024-05-03"])
    assert isinstance(calendar, pd.DatetimeIndex)
    assert list(calendar.strftime("%Y-%m-%d")) == ["2024-05-02", "2024-05-03"]

    sbl_daily_df = pd.DataFrame(
        [
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 2.1,
                "max_rate": 2.5,
                "min_rate": 1.8,
                "median_rate": 2.1,
                "p75_rate": 2.3,
                "p90_rate": 2.4,
                "total_shares": 15_000,
                "trade_count": 3,
                "has_rate_outlier": False,
                "is_rate_outlier": False,
                "is_rate_out_of_bounds": False,
                "source_cache_path": "data/raw/sbl/twse/2024-05-02.json",
            },
            # Non-trading weekend date must be rejected/excluded from aligned panel
            {
                "trade_date": "2024-05-04",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 9.9,
                "max_rate": 9.9,
                "min_rate": 9.9,
                "median_rate": 9.9,
                "p75_rate": 9.9,
                "p90_rate": 9.9,
                "total_shares": 1_000,
                "trade_count": 1,
                "has_rate_outlier": False,
                "is_rate_outlier": False,
                "is_rate_out_of_bounds": False,
                "source_cache_path": "data/raw/sbl/twse/2024-05-04.json",
            },
        ]
    )
    margin_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "symbol": "2330", "margin_balance": 1000.0, "short_sale_balance": 50.0, "data_source": "finmind"},
            {"trade_date": "2024-05-04", "symbol": "2330", "margin_balance": 9999.0, "short_sale_balance": 99.0, "data_source": "finmind"},
        ]
    )
    market_margin_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "market_margin_balance_bn": 2850.0, "data_source": "finmind"},
            {"trade_date": "2024-05-03", "market_margin_balance_bn": 2860.0, "data_source": "finmind"},
        ]
    )

    aligned = align_to_trading_calendar(
        sbl_daily_df, ohlcv_df, margin_df, market_margin_df, calendar
    )
    assert list(aligned["trade_date"]) == ["2024-05-02", "2024-05-03"]
    assert "2024-05-04" not in set(aligned["trade_date"])

    # Zero-trade day 2024-05-03 must keep SBL rate as NaN (never fabricated as 0% or carried forward)
    day2 = aligned[aligned["trade_date"] == "2024-05-03"].iloc[0]
    assert pd.isna(day2["vwap_rate"])
    assert pd.isna(day2["max_rate"])
    assert float(day2["close"]) == pytest.approx(792.0)
    assert float(day2["market_margin_balance_bn"]) == pytest.approx(2860.0)


def test_quality_gate_run_traceability_and_report_json(tmp_path: Path) -> None:
    import json

    from sbl_calc.data.quality_gate import QualityGateResult, run_quality_gate

    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
    )
    valid_cache = cfg.raw_cache_dir / "sbl" / "twse" / "2024-05-02.json"
    valid_cache.parent.mkdir(parents=True, exist_ok=True)
    valid_cache.write_text('{"stat": "OK"}', encoding="utf-8")
    missing_cache = cfg.raw_cache_dir / "sbl" / "twse" / "does_not_exist.json"

    sbl_daily_df = pd.DataFrame(
        [
            {
                "trade_date": "2024-05-02",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 2.2,
                "max_rate": 2.5,
                "min_rate": 2.0,
                "median_rate": 2.2,
                "p75_rate": 2.35,
                "p90_rate": 2.45,
                "total_shares": 20_000,
                "trade_count": 4,
                "has_rate_outlier": False,
                "source_cache_path": str(valid_cache),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "2317",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 22.0,
                "max_rate": 22.0,
                "min_rate": 22.0,
                "median_rate": 22.0,
                "p75_rate": 22.0,
                "p90_rate": 22.0,
                "total_shares": 4_000,
                "trade_count": 1,
                "has_rate_outlier": True,
                "source_cache_path": str(valid_cache),
            },
            {
                "trade_date": "2024-05-02",
                "symbol": "0050",
                "market": "TWSE",
                "asset_type": "ETF",
                "vwap_rate": 1.0,
                "max_rate": 1.0,
                "min_rate": 1.0,
                "median_rate": 1.0,
                "p75_rate": 1.0,
                "p90_rate": 1.0,
                "total_shares": 3_000,
                "trade_count": 1,
                "has_rate_outlier": False,
                "source_cache_path": str(missing_cache),
            },
            {
                "trade_date": "2024-05-04",
                "symbol": "2330",
                "market": "TWSE",
                "asset_type": "stock",
                "vwap_rate": 2.0,
                "max_rate": 2.0,
                "min_rate": 2.0,
                "median_rate": 2.0,
                "p75_rate": 2.0,
                "p90_rate": 2.0,
                "total_shares": 1_000,
                "trade_count": 1,
                "has_rate_outlier": False,
                "source_cache_path": str(valid_cache),
            },
        ]
    )
    ohlcv_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "symbol": "2330", "open": 780.0, "high": 790.0, "low": 775.0, "close": 785.0, "volume": 10000},
            {"trade_date": "2024-05-03", "symbol": "2330", "open": 786.0, "high": 795.0, "low": 782.0, "close": 792.0, "volume": 12000},
            {"trade_date": "2024-05-02", "symbol": "2317", "open": 150.0, "high": 155.0, "low": 148.0, "close": 154.0, "volume": 20000},
        ]
    )
    margin_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "symbol": "2330", "margin_balance": 1000.0, "short_sale_balance": 50.0, "data_source": "finmind"},
        ]
    )
    market_margin_df = pd.DataFrame(
        [
            {"trade_date": "2024-05-02", "market_margin_balance_bn": 2850.0, "data_source": "finmind"},
            {"trade_date": "2024-05-03", "market_margin_balance_bn": 2860.0, "data_source": "finmind"},
        ]
    )

    report_path = cfg.processed_dir / "data_quality_report.json"
    result = run_quality_gate(
        sbl_daily_df,
        ohlcv_df,
        margin_df,
        market_margin_df,
        cfg,
        report_path,
    )

    assert isinstance(result, QualityGateResult)
    assert result.report_path == report_path
    assert report_path.exists()

    # Untraceable row (0050) and non-trading-day row (2024-05-04) excluded; outlier (2317) retained & flagged
    assert len(result.sbl_daily) == 2
    assert set(result.sbl_daily["symbol"]) == {"2330", "2317"}
    row_2317 = result.sbl_daily[result.sbl_daily["symbol"] == "2317"].iloc[0]
    assert float(row_2317["vwap_rate"]) == pytest.approx(22.0)
    assert bool(row_2317["is_rate_outlier"]) is True

    disk_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert disk_report["traceability"]["pass_rate"] == pytest.approx(1.0)
    assert disk_report["traceability"]["untraceable_dropped_count"] == 1
    assert disk_report["anomalies"]["calendar_misaligned_sbl_rows"] == 1
    assert disk_report["anomalies"]["outlier_rate_count"] >= 1
    assert "missingness_pct" in disk_report
    assert set(disk_report["missingness_pct"].keys()) >= {"sbl", "ohlcv", "stock_margin", "market_margin"}
    assert "schema" in disk_report
