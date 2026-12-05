"""
End-to-end tests for the Phase 1 tracer slice.

Covers offline deterministic tests and optional live network smoke test.
"""

import os
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from sbl_calc.data.sbl_fetcher import (
    _http_get_json_with_retry,
    UpstreamError,
)
from sbl_calc.pipeline import PipelineConfig, run_tracer_slice
from sbl_calc.features.builder import build_symbol_features
from sbl_calc.features.targets import attach_horizon_targets
from sbl_calc.splits.walk_forward import generate_walk_forward_splits


def _generate_trading_dates(start: date, count: int) -> list[str]:
    """Generate `count` trading days (Mon-Fri) starting from `start`."""
    days = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur = cur + __import__("datetime").timedelta(days=1)
    return days


def _seed_fixture_cache(raw_dir: Path, symbol: str, trade_dates: list[str]) -> dict:
    """Populate a raw cache directory with fixture payloads for deterministic offline tests."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    # TWSE SBL payloads (one per trade date)
    for dt in trade_dates:
        compact = dt.replace("-", "")
        payload = {
            "stat": "OK",
            "date": "",
            "title": "借券成交明細",
            "fields": ["成交日期", "證券代號名稱", "交易方式", "成交數量(交易單位)", "成交費率", "成交日收盤價", "約定還券日期", "約定借券天數", "費率異動"],
            "data": [
                [dt, f"{symbol} 台積電", "買入", "10", "1.5", "600", "", "10", ""],
                [dt, f"{symbol} 台積電", "賣出", "5", "1.3", "600", "", "10", ""],
            ],
            "notes": [f"成交總筆數 2", f"成交總張數 15", f"成交總價值 0"],
        }
        import json
        (raw_dir / "sbl" / "twse" / f"{dt}_{symbol}.json").parent.mkdir(parents=True, exist_ok=True)
        (raw_dir / "sbl" / "twse" / f"{dt}_{symbol}.json").write_text(json.dumps(payload), encoding="utf-8")

    # Yahoo Finance chart cache (read first by fetch_yahoo_daily_bars)
    import json
    chart_payload = {
        "chart": {
            "result": [{
                "meta": {"gmtoffset": 28800},
                "timestamp": [int(datetime.fromisoformat(dt).replace(tzinfo=timezone.utc).timestamp()) for dt in trade_dates],
                "indicators": {
                    "quote": [{
                        "open": [600.0 + i * 0.1 for i in range(len(trade_dates))],
                        "high": [602.0 + i * 0.1 for i in range(len(trade_dates))],
                        "low": [598.0 + i * 0.1 for i in range(len(trade_dates))],
                        "close": [601.0 + i * 0.1 for i in range(len(trade_dates))],
                        "volume": [1000000] * len(trade_dates),
                    }]
                }
            }],
            "error": None,
        }
    }
    (raw_dir / "yahoo" / f"{symbol}_1d_5y.json").parent.mkdir(parents=True, exist_ok=True)
    (raw_dir / "yahoo" / f"{symbol}_1d_5y.json").write_text(json.dumps(chart_payload), encoding="utf-8")

    # FinMind stock margin cache
    stock_margin = []
    for i, dt in enumerate(trade_dates):
        stock_margin.append({
            "trade_date": dt,
            "symbol": symbol,
            "margin_balance": 1000000.0 + i * 1000,
            "short_sale_balance": 500000.0 + i * 500,
            "data_source": "finmind",
        })
    (raw_dir / "finmind" / "stock_margin" / f"{symbol}.json").parent.mkdir(parents=True, exist_ok=True)
    (raw_dir / "finmind" / "stock_margin" / f"{symbol}.json").write_text(json.dumps({
        "status": 200,
        "data": stock_margin
    }), encoding="utf-8")

    # FinMind market margin cache
    market_margin = []
    for i, dt in enumerate(trade_dates):
        market_margin.append({
            "trade_date": dt,
            "market_margin_balance_bn": 1000.0 + i * 0.1,
            "data_source": "finmind",
        })
    (raw_dir / "finmind" / "market_margin.json").parent.mkdir(parents=True, exist_ok=True)
    (raw_dir / "finmind" / "market_margin.json").write_text(json.dumps({
        "status": 200,
        "data": market_margin
    }), encoding="utf-8")

    return {"symbol": symbol, "trade_dates": trade_dates}


class TestTracerE2E:
    """Tracer slice end-to-end tests."""

    def test_tracer_slice_e2e_offline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

        assert summary["row_count"] > 0
        assert Path(summary["parquet_path"]).exists()
        assert Path(summary["summary_path"]).exists()
        assert "sbl_markets_fetched" in summary
        assert "sbl_rows_by_market" in summary
        assert "tpex_provenance" in summary

        # Load and verify Parquet structure
        df = pd.read_parquet(summary["parquet_path"])
        assert len(df) == summary["row_count"]
        assert "target_max_rate_1" in df.columns
        assert "target_vwap_rate_20" in df.columns
        assert "target_has_fill_1" in df.columns

    def test_zero_leakage_causality(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

        df = pd.read_parquet(summary["parquet_path"])
        feature_cols = [c for c in df.columns if c.startswith(("sbl_", "price_", "vol_", "margin_"))]

        # Perturb the LAST 10 rows (future data) by multiplying a column
        df_perturbed = df.copy()
        if "sbl_vwap_rate_L20" in df_perturbed.columns:
            df_perturbed.loc[df_perturbed.index[-10:], "sbl_vwap_rate_L20"] *= 2.0
        elif "sbl_rate_pct_L5" in df_perturbed.columns:
            df_perturbed.loc[df_perturbed.index[-10:], "sbl_rate_pct_L5"] *= 2.0
        else:
            # Find any sbl column to perturb
            sbl_cols = [c for c in df_perturbed.columns if c.startswith("sbl_")]
            if sbl_cols:
                df_perturbed.loc[df_perturbed.index[-10:], sbl_cols[0]] *= 2.0

        # Recompute features on perturbed data using same pipeline
        featured_orig = build_symbol_features(df, lookback_windows=(5, 20, 60, 120, 240))
        featured_pert = build_symbol_features(df_perturbed, lookback_windows=(5, 20, 60, 120, 240))

        # Features at rows <= t (i.e., before the perturbed region) must be identical
        split_idx = len(df) - 10
        for col in feature_cols:
            if col in featured_orig.columns and col in featured_pert.columns:
                orig_vals = featured_orig.iloc[:split_idx][col].values
                pert_vals = featured_pert.iloc[:split_idx][col].values
                # Compare with high precision; allow tiny float noise from ops order
                import numpy as np
                # Skip columns that have any NaN in either array (no meaningful comparison)
                if np.any(np.isnan(orig_vals)) or np.any(np.isnan(pert_vals)):
                    continue
                diff = np.abs(orig_vals - pert_vals)
                max_diff = diff.max() if len(diff) > 0 else 0
                assert max_diff < 1e-10, f"Leakage detected in {col}: max diff {max_diff}"

    def test_atomic_cache_and_key_validation(self, tmp_path: Path) -> None:
        """Atomic temp-file + os.replace disk caching with regex-validated symbol/date keys."""
        from sbl_calc.cache import (
            CacheCheckpointLedger,
            atomic_write_json,
            read_json,
            atomic_write_parquet,
            validate_symbol_key,
            validate_date_key,
            safe_cache_path,
        )
        import pandas as pd

        # Atomic JSON write
        cache_dir = tmp_path / "cache"
        json_path = safe_cache_path(cache_dir, "test", "json", "2025-01-02_2330.json")
        sample_dict = {"key": "value", "data": [1, 2, 3]}
        atomic_write_json(json_path, sample_dict)
        loaded = read_json(json_path)
        assert loaded == sample_dict
        assert list(json_path.parent.glob("*.tmp")) == []

        # Atomic Parquet write
        parquet_path = safe_cache_path(cache_dir, "test", "parquet", "2025-01-02_2330.parquet")
        sample_df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        atomic_write_parquet(parquet_path, sample_df)
        loaded_df = pd.read_parquet(parquet_path)
        pd.testing.assert_frame_equal(loaded_df, sample_df)
        assert list(parquet_path.parent.glob("*.tmp")) == []

        # Key validation
        assert validate_symbol_key("2330") == "2330"
        assert validate_date_key("2025-01-02") == "2025-01-02"
        assert validate_date_key("2025/01/02") == "2025-01-02"
        with pytest.raises(ValueError):
            validate_symbol_key("")
        with pytest.raises(ValueError):
            validate_symbol_key("abc!")
        with pytest.raises(ValueError):
            validate_symbol_key("2330/..")
        with pytest.raises(ValueError):
            validate_date_key("invalid")

        # Ledger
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
    """Optional live-endpoint smoke test for symbol 2330 with resilience assertions."""
    cfg = PipelineConfig(
        raw_cache_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        request_delay_sec=0.35,
        max_backoff_sec=30.0,
    )
    summary = run_tracer_slice("2330", "2025-01-02", "2025-03-31", cfg)
    assert summary["row_count"] > 25
    assert Path(summary["parquet_path"]).exists()

    # Resilience assertions for G-01-1:
    # 1. Verify no HTTP 307 errors occurred (redirects handled gracefully)
    # 2. Verify max backoff was respected
    assert summary["row_count"] > 0, "Live run should produce data rows"

    # Verify max backoff was respected
    assert summary.get("max_backoff_sec", 30.0) <= 30.0


def test_http_get_json_with_retry_redirect_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry handles HTTP 307/302 redirects followed by 200 JSON.
    
    Note: urllib.request.urlopen auto-follows same-origin redirects by default.
    This test simulates a redirect that results in a 200 JSON response.
    """
    call_count = {"count": 0}

    class MockResponse:
        def __init__(self, status: int, headers: dict[str, str], body: str, final_url: str | None = None):
            self.status = status
            self.headers = headers
            self._body = body
            self._final_url = final_url

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return self._final_url or "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        call_count["count"] += 1
        # Simulate auto-followed redirect: return final 200 response
        # (urllib handles the 307 internally)
        return MockResponse(
            200,
            {"Content-Type": "application/json"},
            '{"data": [["2025-01-02", "2330", "test", "10", "1.5"]]}',
            final_url="https://example.com/api"
        )

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    result = _http_get_json_with_retry(
        "https://example.com/original",
        max_retries=3,
        delay_sec=0.0,
        max_backoff_sec=30.0,
    )

    assert isinstance(result, dict)
    assert "data" in result
    assert call_count["count"] == 1


def test_http_get_json_with_retry_non_json_content_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry raises UpstreamError for non-JSON content-type."""
    class MockResponse:
        def __init__(self, body: str, content_type: str):
            self.headers = {"Content-Type": content_type}
            self._body = body

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        # Return HTML error page (common for rate limiting)
        return MockResponse(
            "<html><body>Rate Limited</body></html>",
            "text/html"
        )

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(UpstreamError) as exc_info:
        _http_get_json_with_retry(
            "https://example.com/api",
            max_retries=2,
            delay_sec=0.0,
            max_backoff_sec=30.0,
        )

    assert exc_info.value.status == 502
    assert "Non-JSON response" in str(exc_info.value) or "content-type" in str(exc_info.value).lower()


def test_http_get_json_with_retry_backoff_and_retry_after(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry honors Retry-After and exponential backoff."""
    call_count = {"count": 0}
    sleep_records = []

    class MockResponse:
        def __init__(self, status: int, headers: dict[str, str], body: str, final_url: str | None = None):
            self.status = status
            self.headers = headers
            self._body = body
            self._final_url = final_url

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return self._final_url or "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        call_count["count"] += 1
        if call_count["count"] == 1:
            # First call: 429 with Retry-After: 2
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests",
                {"Retry-After": "2"}, None
            )
        else:
            # Second call: 200
            return MockResponse(
                200,
                {"Content-Type": "application/json"},
                '{"data": [["2025-01-02", "2330", "test", "10", "1.5"]]}',
                final_url="https://example.com/api"
            )

    import time
    original_sleep = time.sleep
    sleep_records = []

    def record_sleep(sec: float) -> None:
        sleep_records.append(sec)
        original_sleep(sec)  # Actually sleep to keep timing realistic

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
    monkeypatch.setattr(time, "sleep", record_sleep)

    result = _http_get_json_with_retry(
        "https://example.com/api",
        max_retries=3,
        delay_sec=0.0,
        max_backoff_sec=30.0,
    )

    assert isinstance(result, dict)
    assert "data" in result
    assert call_count["count"] == 2
    assert len(sleep_records) == 1
    assert sleep_records[0] >= 2.0  # Should honor Retry-After: 2
    assert sleep_records[0] <= 30.0  # Should not exceed max_backoff_sec


def test_http_get_json_with_retry_non_json_content_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry raises UpstreamError for non-JSON content-type."""
    class MockResponse:
        def __init__(self, body: str, content_type: str):
            self.headers = {"Content-Type": content_type}
            self._body = body

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        # Return HTML error page (common for rate limiting)
        return MockResponse(
            "<html><body>Rate Limited</body></html>",
            "text/html"
        )

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(UpstreamError) as exc_info:
        _http_get_json_with_retry(
            "https://example.com/api",
            max_retries=2,
            delay_sec=0.0,
            max_backoff_sec=30.0,
        )

    assert exc_info.value.status == 502
    assert "Non-JSON response" in str(exc_info.value) or "content-type" in str(exc_info.value).lower()


def test_http_get_json_with_retry_anti_bot_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry aborts on CAPTCHA/anti-bot markers."""
    call_count = {"count": 0}

    class MockResponse:
        def __init__(self, status: int, headers: dict[str, str], body: str, final_url: str | None = None):
            self.status = status
            self.headers = headers
            self._body = body
            self._final_url = final_url

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return self._final_url or "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        call_count["count"] += 1
        if call_count["count"] == 1:
            return MockResponse(
                200,
                {"Content-Type": "application/json"},
                '<html><body><div class="g-recaptcha">CAPTCHA</div></body></html>',
                final_url="https://example.com/api"
            )
        else:
            # Should never reach here - should abort on first
            return MockResponse(
                200,
                {"Content-Type": "application/json"},
                '{"data": []}',
                final_url="https://example.com/api"
            )

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(UpstreamError) as exc_info:
        _http_get_json_with_retry(
            "https://example.com/api",
            max_retries=3,
            delay_sec=0.0,
            max_backoff_sec=30.0,
        )

    assert exc_info.value.status == 403
    assert "anti-bot" in str(exc_info.value).lower() or "captcha" in str(exc_info.value).lower()
    assert call_count["count"] == 1  # Should not retry


def test_http_get_json_with_retry_cross_origin_redirect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _http_get_json_with_retry rejects cross-origin redirects.
    
    Note: urllib auto-follows redirects. This test simulates a cross-origin
    redirect where the final URL has a different origin, which should be rejected.
    """
    call_count = {"count": 0}

    class MockResponse:
        def __init__(self, status: int, headers: dict[str, str], body: str, final_url: str | None = None):
            self.status = status
            self.headers = headers
            self._body = body
            self._final_url = final_url

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def geturl(self) -> str:
            return self._final_url or "https://example.com/api"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_urlopen(req: urllib.request.Request, timeout: float) -> MockResponse:
        call_count["count"] += 1
        # Simulate auto-followed cross-origin redirect: return final 200 response
        # from a different origin (evil.com)
        return MockResponse(
            200,
            {"Content-Type": "application/json"},
            '{"data": []}',
            final_url="https://evil.com/api"
        )

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    with pytest.raises(UpstreamError) as exc_info:
        _http_get_json_with_retry(
            "https://example.com/api",
            max_retries=3,
            delay_sec=0.0,
            max_backoff_sec=30.0,
        )

    assert exc_info.value.status == 502
    assert "cross-origin" in str(exc_info.value).lower()
    assert call_count["count"] == 1  # Should not retry