"""Task 1 portion: DbCache store round-trip, TTL, corrupt degradation, config precedence."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd
import pytest

from sbl_calc.config import PipelineConfig
from sbl_calc.data.db_cache import DbCache, open_db_cache, resolve_db_path
from sbl_calc.data.market_fetcher import MARKET_MARGIN_COLUMNS, STOCK_MARGIN_COLUMNS, YAHOO_BAR_COLUMNS
from sbl_calc.data.sbl_fetcher import DAILY_SBL_COLUMNS


def _sbl_row(date: str = "2026-01-05", vwap: float = 1.5) -> pd.DataFrame:
    return pd.DataFrame([{
        "trade_date": date, "symbol": "2330", "market": "TWSE", "asset_type": "stock",
        "vwap_rate": vwap, "max_rate": 2.0, "min_rate": 1.0, "median_rate": vwap,
        "p75_rate": 1.8, "p90_rate": 1.9, "total_shares": 1000, "trade_count": 3,
        "has_rate_outlier": False, "source_cache_path": "x.json",
    }])


def _ohlcv_row(date: str = "2026-01-05", close: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame([{
        "trade_date": date, "symbol": "2330", "open": 99.0, "high": 101.0,
        "low": 98.0, "close": close, "volume": 5000,
    }])


def test_raw_round_trip_and_ttl(tmp_path: Path) -> None:
    store = DbCache(tmp_path / "cache.db")
    assert store.is_available()
    store.put_raw("yahoo_resolve", "2330", {"symbol": "2330.TW"})
    assert store.get_raw("yahoo_resolve", "2330") == {"symbol": "2330.TW"}
    assert store.get_raw("yahoo_resolve", "2330", max_age_sec=3600) == {"symbol": "2330.TW"}
    # Backdate fetched_at beyond TTL via direct sqlite manipulation.
    conn = sqlite3.connect(str(tmp_path / "cache.db"))
    conn.execute("UPDATE raw_payload_cache SET fetched_at=? WHERE source='yahoo_resolve'", (time.time() - 7200,))
    conn.commit(); conn.close()
    assert store.get_raw("yahoo_resolve", "2330", max_age_sec=3600) is None
    # max_age_sec None = never stale.
    assert store.get_raw("yahoo_resolve", "2330", max_age_sec=None) == {"symbol": "2330.TW"}


def test_upsert_sbl_idempotent_and_columns(tmp_path: Path) -> None:
    store = DbCache(tmp_path / "cache.db")
    assert store.upsert_sbl_daily(_sbl_row(vwap=1.5), source="test") == 1
    assert store.upsert_sbl_daily(_sbl_row(vwap=2.5), source="test") == 1
    df = store.get_sbl_daily("2330")
    assert list(df.columns) == list(DAILY_SBL_COLUMNS)
    assert len(df) == 1
    assert float(df.iloc[0]["vwap_rate"]) == 2.5
    assert bool(df.iloc[0]["has_rate_outlier"]) is False
    assert store.max_sbl_date("2330") == "2026-01-05"
    assert store.max_sbl_date("9999") is None


def test_upsert_ohlcv_stock_margin_market_margin_columns(tmp_path: Path) -> None:
    store = DbCache(tmp_path / "cache.db")
    assert store.upsert_ohlcv_daily(_ohlcv_row(close=100.0), source="yahoo") == 1
    assert store.upsert_ohlcv_daily(_ohlcv_row(close=110.0), source="yahoo") == 1
    o = store.get_ohlcv_daily("2330")
    assert list(o.columns) == list(YAHOO_BAR_COLUMNS)
    assert len(o) == 1 and float(o.iloc[0]["close"]) == 110.0
    assert store.max_ohlcv_date("2330") == "2026-01-05"

    sm = pd.DataFrame([{"trade_date": "2026-01-05", "symbol": "2330", "margin_balance": 1000.0,
                       "short_sale_balance": 50.0, "data_source": "finmind"}])
    assert store.upsert_stock_margin_daily(sm, source="finmind") == 1
    sdf = store.get_stock_margin_daily("2330")
    assert list(sdf.columns) == list(STOCK_MARGIN_COLUMNS)
    assert store.max_stock_margin_date("2330") == "2026-01-05"

    mm = pd.DataFrame([{"trade_date": "2026-01-05", "market_margin_balance_bn": 123.4, "data_source": "finmind"}])
    assert store.upsert_market_margin_daily(mm, source="finmind") == 1
    mdf = store.get_market_margin_daily()
    assert list(mdf.columns) == list(MARKET_MARGIN_COLUMNS)
    assert store.max_market_margin_date() == "2026-01-05"


def test_corrupt_db_degrades(tmp_path: Path) -> None:
    p = tmp_path / "cache.db"
    p.write_bytes(b"not a database")
    store = DbCache(p)
    assert store.is_available() is False
    assert store.get_raw("yahoo_resolve", "2330") is None
    assert store.upsert_sbl_daily(_sbl_row(), source="test") == 0
    assert store.stats() == {}
    # No exception escapes any public method.
    assert store.get_sbl_daily("2330").empty
    assert store.max_sbl_date("2330") is None
    store.put_raw("a", "b", {"x": 1})  # no raise
    assert store.get_meta("k") is None
    store.set_meta("k", "v")  # no raise


def test_config_db_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SBL_CACHE_DB", raising=False)
    cfg = PipelineConfig(raw_cache_dir=tmp_path)
    assert cfg.resolved_db_path() == tmp_path / "cache.db"
    assert cfg.db_enabled is True and cfg.db_path is None

    explicit = tmp_path / "explicit.db"
    cfg2 = PipelineConfig(raw_cache_dir=tmp_path, db_path=explicit)
    assert cfg2.resolved_db_path() == explicit

    env_path = tmp_path / "env.db"
    monkeypatch.setenv("SBL_CACHE_DB", str(env_path))
    cfg3 = PipelineConfig(raw_cache_dir=tmp_path)
    assert cfg3.resolved_db_path() == env_path
    # Explicit wins over env.
    cfg4 = PipelineConfig(raw_cache_dir=tmp_path, db_path=explicit)
    assert cfg4.resolved_db_path() == explicit

    cfg5 = PipelineConfig(raw_cache_dir=tmp_path, db_enabled=False)
    assert cfg5.resolved_db_path() is None

    # resolve_db_path mirrors precedence; open_db_cache(None) is None.
    assert resolve_db_path(tmp_path, explicit) == explicit
    assert resolve_db_path(tmp_path, None) == env_path
    assert open_db_cache(None) is None
    assert open_db_cache(env_path) is not None
