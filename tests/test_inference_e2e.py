"""Offline end-to-end tests for Phase 5 live inference system v1 (SYST-01 / SYST-02).

Verifies:
1. run_inference('2330') output schema: horizons (1/3/5/20), quantile_strategies
   (conservative/balanced/aggressive), model_version, inference_at, source.
2. Model load failure returns explicit error status without crashing.
3. Missing-data / non-SBL-active symbols return available=False with explicit reason.
4. Causal <= t zero-leakage invariance in feature building & inference.
5. No model training functionality in frontend (site/public/) or server.py (D-02).
6. Local server (/api/health, /, /api/infer, path traversal guard, invalid symbol 400)
   and one-click start.bat verification.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import server  # noqa: E402
from sbl_calc.features.builder import build_symbol_features  # noqa: E402
from sbl_calc.inference import (  # noqa: E402
    clear_model_cache,
    normalize_tw_symbol,
    run_inference,
)


def _make_synthetic_frames(n_days: int = 40, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    closes = 500.0 + np.cumsum(rng.normal(0.0, 5.0, size=n_days))
    ohlcv = pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": "2330",
            "open": closes - 1.0,
            "high": closes + 3.0,
            "low": closes - 3.0,
            "close": closes,
            "volume": rng.integers(10_000_000, 30_000_000, size=n_days),
        }
    )
    rates = np.clip(2.0 + rng.normal(0.0, 0.3, size=n_days), 0.1, 15.0)
    sbl = pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": "2330",
            "vwap_rate": rates,
            "max_rate": rates + 0.5,
            "min_rate": np.maximum(0.05, rates - 0.3),
            "median_rate": rates,
            "total_shares": rng.integers(50_000, 500_000, size=n_days),
            "trade_count": rng.integers(1, 20, size=n_days),
        }
    )
    margin = pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": "2330",
            "margin_balance": rng.integers(15_000, 25_000, size=n_days).astype(float),
            "short_sale_balance": rng.integers(500, 1_500, size=n_days).astype(float),
        }
    )
    mkt_margin = pd.DataFrame(
        {
            "trade_date": dates,
            "market_margin_balance_bn": np.linspace(2800.0, 3000.0, n_days),
        }
    )
    return sbl, ohlcv, margin, mkt_margin


def test_run_inference_2330_output_structure() -> None:
    """Offline inference on 2330 returns full horizons, quantile_strategies, model_version, inference_at."""
    result = run_inference("2330", use_live_fetch=False)
    assert isinstance(result, dict)
    assert result["symbol"] == "2330"
    assert result["available"] is True
    assert result["status"] in {"ok", "partial"}
    assert result["model_version"] is not None
    assert isinstance(result["inference_at"], str) and "T" in result["inference_at"]
    assert isinstance(result.get("source"), dict) and "sbl" in result["source"]

    horizons = result["horizons"]
    assert set(horizons.keys()) == {"1", "3", "5", "20"}
    for h_key, h_data in horizons.items():
        assert h_data["horizon_days"] == int(h_key)
        assert 0.01 <= h_data["optimal_rate_pct"] <= 20.0
        assert set(h_data["strategies"].keys()) == {"conservative", "balanced", "aggressive"}
        for strat in h_data["strategies"].values():
            assert 0.01 <= strat["recommended_rate_pct"] <= 20.0
            assert 0.0 <= strat["expected_fill_rate"] <= 1.0

    q_strats = result["quantile_strategies"]
    assert set(q_strats.keys()) == {"conservative", "balanced", "aggressive"}
    for sname, sdata in q_strats.items():
        assert set(sdata["by_horizon"].keys()) == {"1", "3", "5", "20"}
        assert 0.01 <= sdata["recommended_rate_pct"] <= 20.0
        assert 0.0 <= sdata["expected_fill_rate"] <= 1.0


def test_model_load_failure_returns_explicit_error(tmp_path: Path) -> None:
    """Missing or corrupt model artifact returns available=False, status='error', explicit reason."""
    clear_model_cache()
    missing_model = tmp_path / "nonexistent_bundle.joblib"
    result = run_inference(
        "2330",
        use_live_fetch=False,
        model_bundle_path=missing_model,
        allow_external_paths=True,
    )
    assert result["available"] is False
    assert result["status"] == "error"
    assert result["reason"] and "模型載入失敗" in result["reason"]
    assert result["horizons"] == {}
    assert result["quantile_strategies"] == {}

    # Untrusted external path rejected when allow_external_paths=False (T-05-03 / T-05-05).
    dummy_file = tmp_path / "external.joblib"
    dummy_file.write_bytes(b"not-a-joblib")
    untrusted = run_inference(
        "2330",
        use_live_fetch=False,
        model_bundle_path=dummy_file,
        allow_external_paths=False,
    )
    assert untrusted["available"] is False
    assert untrusted["status"] == "error"
    assert "非受信任路徑" in untrusted["reason"]


def test_missing_data_and_non_sbl_active_symbol() -> None:
    """Missing SBL or non-SBL-active symbol returns available=False with clear reason (no fake rates)."""
    # Completely missing data (unknown symbol offline)
    missing = run_inference("9999", use_live_fetch=False)
    assert missing["available"] is False
    assert missing["status"] == "unavailable"
    assert missing["reason"]
    assert missing["horizons"] == {}
    assert missing["quantile_strategies"] == {}

    # Price available, but zero SBL trades (non-SBL-active)
    _, ohlcv, margin, mkt_margin = _make_synthetic_frames(25)
    empty_sbl = pd.DataFrame(columns=["trade_date", "symbol", "vwap_rate", "max_rate", "total_shares", "trade_count"])
    non_sbl = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=empty_sbl,
        ohlcv_df=ohlcv,
        margin_df=margin,
        market_margin_df=mkt_margin,
    )
    assert non_sbl["available"] is False
    assert non_sbl["status"] == "unavailable"
    assert "無借券成交資料" in non_sbl["reason"]
    assert non_sbl["horizons"] == {}


def test_causal_zero_leakage_invariance() -> None:
    """Mutating future rows (> t) must not alter features or inference at day t (D-04, T-05-04)."""
    sbl, ohlcv, margin, mkt_margin = _make_synthetic_frames(40, seed=123)
    cutoff = 25

    panel_full = ohlcv.merge(sbl, on=["trade_date", "symbol"], how="left").merge(
        margin, on=["trade_date", "symbol"], how="left"
    ).merge(mkt_margin, on="trade_date", how="left")
    panel_mutated = panel_full.copy()
    panel_mutated.loc[cutoff:, "close"] = 9999.0
    panel_mutated.loc[cutoff:, "vwap_rate"] = 19.9
    panel_mutated.loc[cutoff:, "max_rate"] = 20.0
    panel_mutated.loc[cutoff:, "margin_balance"] = 999_999.0

    feat_orig = build_symbol_features(panel_full).iloc[:cutoff]
    feat_mut = build_symbol_features(panel_mutated).iloc[:cutoff]
    pd.testing.assert_frame_equal(feat_orig, feat_mut, check_exact=False, rtol=1e-12, atol=1e-12)

    res_a = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=sbl.iloc[:cutoff],
        ohlcv_df=ohlcv.iloc[:cutoff],
        margin_df=margin.iloc[:cutoff],
        market_margin_df=mkt_margin.iloc[:cutoff],
    )
    res_b = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=sbl.iloc[:cutoff].copy(),
        ohlcv_df=ohlcv.iloc[:cutoff].copy(),
        margin_df=margin.iloc[:cutoff].copy(),
        market_margin_df=mkt_margin.iloc[:cutoff].copy(),
    )
    assert res_a["available"] is True
    assert res_a["horizons"] == res_b["horizons"]


def test_no_model_training_in_interface_or_server() -> None:
    """System v1 MUST NOT expose model training endpoints or UI buttons (D-02)."""
    server_src = (PROJECT_ROOT / "server.py").read_text(encoding="utf-8")
    assert "/api/train" not in server_src
    assert "/api/retrain" not in server_src
    assert "train_and_export" not in server_src
    assert "train_hazard_rate_model" not in server_src
    assert '"training_enabled": False' in server_src

    for name in ("index.html", "app.js", "style.css"):
        content = (PROJECT_ROOT / "site" / "public" / name).read_text(encoding="utf-8")
        assert "/api/train" not in content
        assert "開始訓練" not in content
        assert "重新訓練" not in content
        assert not re.search(r"(?<!已)訓練模型", content)

    start_bat = (PROJECT_ROOT / "start.bat").read_text(encoding="utf-8")
    assert "server.py" in start_bat


def test_symbol_validation_rejects_injection() -> None:
    """Symbol normalization rejects path traversal and non-TW symbols (T-05-01)."""
    assert normalize_tw_symbol("2330") == "2330"
    assert normalize_tw_symbol("2330.TW") == "2330"
    assert normalize_tw_symbol("TW:00878") == "00878"
    for bad in ("../etc/passwd", "2330;rm", "", "ABC", "12345678"):
        with pytest.raises(ValueError):
            normalize_tw_symbol(bad)


def test_local_server_health_static_and_infer_endpoints() -> None:
    """Spin up local ThreadingHTTPServer on port 0 and verify /api/health, /, /api/infer, and guards."""
    httpd = server.create_server(host="127.0.0.1", port=0, preload=True)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/health
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["static_dir_exists"] is True
            assert health["model_ready"] is True
            assert health["training_enabled"] is False

        # 2. Static index.html
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "台股雙向借券出借利率計算機" in html
            assert "symbolInput" in html

        # 3. /api/infer?symbol=2330&live=0 (offline deterministic)
        with urllib.request.urlopen(f"{base}/api/infer?symbol=2330&live=0", timeout=10) as resp:
            assert resp.status == 200
            infer = json.loads(resp.read().decode("utf-8"))
            assert infer["available"] is True
            assert set(infer["horizons"].keys()) == {"1", "3", "5", "20"}
            assert set(infer["quantile_strategies"].keys()) == {"conservative", "balanced", "aggressive"}

        # 4. /api/infer missing symbol returns 200 with available=False
        with urllib.request.urlopen(f"{base}/api/infer?symbol=9999&live=0", timeout=5) as resp:
            assert resp.status == 200
            missing = json.loads(resp.read().decode("utf-8"))
            assert missing["available"] is False
            assert missing["reason"]

        # 5. Invalid symbol returns 400
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/infer?symbol=../bad", timeout=5)
        assert exc_info.value.code == 400

        # 6. Unknown /api/train endpoint returns 404 (no training API)
        with pytest.raises(urllib.error.HTTPError) as train_exc:
            urllib.request.urlopen(f"{base}/api/train", timeout=5)
        assert train_exc.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)
