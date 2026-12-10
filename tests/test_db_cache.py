"""Task 1 portion: DbCache store round-trip, TTL, corrupt degradation, config precedence."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd
import pytest

from sbl_calc.config import PipelineConfig
from sbl_calc.data import market_fetcher, sbl_fetcher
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


# ===================== Task 2 tests (b)-(e) =====================

def _sbl_payload(date_roc: str = "113年05月02日") -> dict:
    return {"stat": "OK", "data": [[date_roc, "2330 台積電", "競價", "5", "2.00"]]}


def _finmind_sm_payload() -> dict:
    return {"status": 200, "data": [{"date": "2024-05-02", "MarginPurchaseTodayBalance": 1200, "ShortSaleTodayBalance": 80},
                                   {"date": "2024-05-03", "MarginPurchaseTodayBalance": 1300, "ShortSaleTodayBalance": 90}]}


def _yahoo_chart_payload() -> dict:
    return {"chart": {"result": [{"meta": {"gmtoffset": 28800}, "timestamp": [1714608000, 1714694400],
            "indicators": {"quote": [{"open": [500.0, 505.0], "high": [510.0, 515.0], "low": [495.0, 500.0],
                                      "close": [504.0, 512.0], "volume": [1200000, 1500000]}]}}], "error": None}}


def test_second_call_zero_network_sbl_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "cache.db"
    calls: list[str] = []
    def stub(url: str, **kw):  # type: ignore[no-untyped-def]
        calls.append(url)
        return _sbl_payload()
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", stub)
    f1 = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", "2024-05-03", tmp_path / "raw", delay_sec=0.0, db_path=db)
    # delete JSON cache between calls -> DB must serve with zero network
    json_file = sbl_fetcher.sbl_twse_range_cache_path(tmp_path / "raw", "2024-05-02", "2024-05-03", None)
    if json_file.exists():
        json_file.unlink()
    f2 = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", "2024-05-03", tmp_path / "raw", delay_sec=0.0, db_path=db)
    assert len(calls) == 1
    assert len(f1) == len(f2) == 1


def test_second_call_zero_network_finmind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "cache.db"
    calls: list[str] = []
    def stub(url: str, **kw):  # type: ignore[no-untyped-def]
        calls.append(url)
        return _finmind_sm_payload()
    monkeypatch.setattr(market_fetcher, "_http_get_json_with_retry", stub)
    f1 = market_fetcher.fetch_finmind_stock_margin("2330", tmp_path / "raw", delay_sec=0.0, db_path=db)
    jf = market_fetcher.finmind_stock_margin_cache_path(tmp_path / "raw", "2330")
    if jf.exists():
        jf.unlink()
    f2 = market_fetcher.fetch_finmind_stock_margin("2330", tmp_path / "raw", delay_sec=0.0, db_path=db)
    assert len(calls) == 1
    assert len(f1) == len(f2) == 2


def test_second_call_zero_network_yahoo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "cache.db"
    monkeypatch.setattr(market_fetcher, "_resolved_yahoo", {})
    chart_calls: list[str] = []
    def fake_chart(ysym, interval="1d", rng="5y", **kw):  # type: ignore[no-untyped-def]
        chart_calls.append(ysym)
        return _yahoo_chart_payload()
    monkeypatch.setattr(market_fetcher, "fetch_yahoo_chart", fake_chart)
    monkeypatch.setattr(market_fetcher, "resolve_yahoo", lambda sym, **kw: "2330.TW")
    f1 = market_fetcher.fetch_yahoo_daily_bars("2330", tmp_path / "raw", delay_sec=0.0, db_path=db)
    jf = market_fetcher.yahoo_chart_cache_path(tmp_path / "raw", "2330", interval="1d", rng="5y")
    if jf.exists():
        jf.unlink()
    monkeypatch.setattr(market_fetcher, "_resolved_yahoo", {})
    f2 = market_fetcher.fetch_yahoo_daily_bars("2330", tmp_path / "raw", delay_sec=0.0, db_path=db)
    assert len(chart_calls) == 1
    assert len(f1) == len(f2) == 2


def test_historical_never_refetched_and_today_revalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date as _date
    db = tmp_path / "cache.db"
    calls: list[str] = []
    def stub(url: str, **kw):  # type: ignore[no-untyped-def]
        calls.append(url)
        return _sbl_payload("113年05月02日")
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", stub)
    # Past weekday: first call caches; delete JSON; 2nd serves DB; stub that raises must not be hit.
    sbl_fetcher.fetch_sbl_day_twse("2024-05-02", tmp_path / "raw", delay_sec=0.0, db_path=db)
    jf = sbl_fetcher.sbl_twse_cache_path(tmp_path / "raw", "2024-05-02", None)
    if jf.exists():
        jf.unlink()
    def boom(url: str, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("network must not be called for historical DB hit")
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", boom)
    out = sbl_fetcher.fetch_sbl_day_twse("2024-05-02", tmp_path / "raw", delay_sec=0.0, db_path=db)
    assert not out.empty

    # Range including today with TTL: immediate 2nd = no network; backdate beyond TTL ->
    # exactly one revalidation; empty revalidation must preserve good DB payload.
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", stub)
    calls.clear()
    today = _date.today().isoformat()
    r1 = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", today, tmp_path / "raw", delay_sec=0.0,
                                          max_age_sec=3600, db_path=db)
    assert len(calls) == 1 and not r1.empty
    r2 = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", today, tmp_path / "raw", delay_sec=0.0,
                                          max_age_sec=3600, db_path=db)
    assert len(calls) == 1 and not r2.empty
    store = DbCache(db)
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE raw_payload_cache SET fetched_at=? WHERE source='sbl_twse_range'", (time.time() - 7200,))
    conn.commit(); conn.close()
    # Also expire the JSON tier so the call must revalidate over the network.
    _rj = sbl_fetcher.sbl_twse_range_cache_path(tmp_path / "raw", "2024-05-02", today, None)
    if _rj.exists():
        _rj.unlink()
    def empty_stub(url: str, **kw):  # type: ignore[no-untyped-def]
        calls.append(url)
        return {"stat": "OK", "data": []}
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", empty_stub)
    r3 = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", today, tmp_path / "raw", delay_sec=0.0,
                                          max_age_sec=3600, db_path=db)
    assert r3.empty
    assert len(calls) == 2  # exactly one revalidation
    assert store.get_raw("sbl_twse_range", f"range:2024-05-02:{today}:") is not None  # preserved


def test_warm_db_gather_zero_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date as _date
    import sbl_calc.inference as inference
    today = _date.today().isoformat()
    db = tmp_path / "cache.db"
    store = DbCache(db)
    store.upsert_sbl_daily(_sbl_row(date=today), source="test")
    store.upsert_ohlcv_daily(_ohlcv_row(date=today), source="yahoo")
    store.upsert_stock_margin_daily(pd.DataFrame([{"trade_date": today, "symbol": "2330",
        "margin_balance": 1000.0, "short_sale_balance": 50.0, "data_source": "finmind"}]), source="finmind")
    store.upsert_market_margin_daily(pd.DataFrame([{"trade_date": today,
        "market_margin_balance_bn": 123.4, "data_source": "finmind"}]), source="finmind")
    monkeypatch.setattr(inference, "_load_local_symbol_parquet", lambda *a, **kw: pd.DataFrame())
    def boom(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("network must not be called with warm DB")
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", boom)
    monkeypatch.setattr(market_fetcher, "_http_get_json_with_retry", boom)
    monkeypatch.setattr(market_fetcher, "fetch_yahoo_chart", boom)
    monkeypatch.setattr(market_fetcher, "resolve_yahoo", boom)
    cfg = PipelineConfig(raw_cache_dir=tmp_path / "raw", db_path=db)
    sbl, ohlcv, margin, mkt, sources, warnings = inference._gather_symbol_frames("2330", cfg=cfg, use_live_fetch=True)
    assert sources == {"sbl": "db_cache", "price": "db_cache", "margin": "db_cache", "market_margin": "db_cache"}
    assert not sbl.empty and not ohlcv.empty and not margin.empty and not mkt.empty
    assert not any("抓取失敗" in w for w in warnings)


def test_corrupt_db_degrades_to_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sbl_calc.cache import atomic_write_json
    import sbl_calc.inference as inference
    db = tmp_path / "cache.db"
    db.write_bytes(b"not a database")
    raw = tmp_path / "raw"
    cache_path = sbl_fetcher.sbl_twse_range_cache_path(raw, "2024-05-02", "2024-05-03", None)
    atomic_write_json(cache_path, _sbl_payload())
    def boom(url: str, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("network must not be called; JSON fallback must serve")
    monkeypatch.setattr(sbl_fetcher, "_http_get_json_with_retry", boom)
    out = sbl_fetcher.fetch_sbl_range_twse("2024-05-02", "2024-05-03", raw, delay_sec=0.0, db_path=db)
    assert not out.empty and len(out) == 1
    # _gather with injected frames + corrupt DB returns them unchanged, sources injected.
    inj_sbl = _sbl_row(); inj_ohlcv = _ohlcv_row()
    inj_m = pd.DataFrame([{"trade_date": "2026-01-05", "symbol": "2330", "margin_balance": 1.0, "short_sale_balance": 2.0, "data_source": "finmind"}])
    inj_mm = pd.DataFrame([{"trade_date": "2026-01-05", "market_margin_balance_bn": 1.0, "data_source": "finmind"}])
    cfg = PipelineConfig(raw_cache_dir=raw, db_path=db)
    sbl, ohlcv, margin, mkt, sources, _w = inference._gather_symbol_frames(
        "2330", cfg=cfg, use_live_fetch=True, sbl_df=inj_sbl, ohlcv_df=inj_ohlcv, margin_df=inj_m, market_margin_df=inj_mm)
    assert sources == {"sbl": "injected", "price": "injected", "margin": "injected", "market_margin": "injected"}
    assert len(sbl) == 1 and len(ohlcv) == 1


# ===================== Task 3 test (f) =====================

def test_server_quote_survives_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import server as srv
    monkeypatch.setenv("SBL_CACHE_DB", str(tmp_path / "cache.db"))
    srv._reset_db_store()
    srv._cache.clear()
    srv._resolved_yahoo.clear()
    # ts1/ts2 in Asia/Taipei (+28800): 2024-05-02 / 2024-05-03 morning.
    def canned_chart() -> dict:
        return {"chart": {"result": [{
            "meta": {"gmtoffset": 28800, "regularMarketPrice": 100.0, "regularMarketTime": 1714694400,
                     "previousClose": 99.0, "shortName": "TSMC", "currency": "TWD"},
            "timestamp": [1714608000, 1714694400],
            "indicators": {"quote": [{"open": [99.0, 100.0], "high": [101.0, 102.0],
                                      "low": [98.0, 99.0], "close": [99.5, 100.0], "volume": [1000, 2000]}]},
        }], "error": None}}
    http_calls: list[str] = []
    def counting_http(url: str, **kw):  # type: ignore[no-untyped-def]
        http_calls.append(url)
        return canned_chart()
    monkeypatch.setattr(srv, "_http_json", counting_http)
    q1 = srv.build_quote("2330")
    assert q1["ok"] is True and q1["available"] is True and q1["spot"] == 100.0
    assert len(http_calls) >= 1
    # Simulate restart: clear in-memory L1 + DB singleton, network now forbidden.
    srv._cache.clear()
    srv._resolved_yahoo.clear()
    srv._reset_db_store()
    def boom_http(url: str, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("network must not be called on warm DB after restart")
    monkeypatch.setattr(srv, "_http_json", boom_http)
    q2 = srv.build_quote("2330")
    assert q2["ok"] is True and q2["available"] is True and q2["spot"] == 100.0
    store = srv._get_db_store()
    assert store is not None
    assert store.get_raw("server_yahoo_resolve", "2330") is not None
    # Health never fails and exposes db_cache stats.
    health = srv.get_health_payload()
    assert health["ok"] is True and "db_cache" in health
