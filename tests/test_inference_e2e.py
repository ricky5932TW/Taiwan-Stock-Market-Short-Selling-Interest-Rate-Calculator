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
    ModelLoadError,
    _predict_phase2_rate,
    clear_model_cache,
    load_models,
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


def test_phase2_predict_parity_and_dynamic_lookback() -> None:
    """_predict_phase2_rate must match model.predict(x_raw) within 1e-12 (no double-scaling) and use best lookbacks."""
    models = load_models()
    bundle = models["phase2_bundle"]
    best_lb_map = models["best_lookback_per_horizon"]
    assert best_lb_map == {1: 20, 3: 5, 5: 5, 20: 5}

    sbl, ohlcv, margin, mkt_margin = _make_synthetic_frames(60, seed=7)
    panel = (
        ohlcv.merge(sbl, on=["trade_date", "symbol"], how="left")
        .merge(margin, on=["trade_date", "symbol"], how="left")
        .merge(mkt_margin, on="trade_date", how="left")
    )
    latest_row = build_symbol_features(panel).iloc[[-1]].copy()

    for h, expected_lb in best_lb_map.items():
        pred_rate, used_lb = _predict_phase2_rate(bundle, latest_row, h, best_lookback_map=best_lb_map)
        assert used_lb == expected_lb
        assert pred_rate is not None

        cell = bundle["cells"][f"L{expected_lb}_H{h}"]
        feats = cell["feature_columns"]
        medians = cell.get("medians") or {}
        vals = []
        for col in feats:
            v = latest_row[col].iloc[-1] if col in latest_row.columns else np.nan
            num = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
            if pd.isna(num) or not np.isfinite(float(num)):
                med = medians.get(col)
                num = 0.0 if med is None or not np.isfinite(float(med)) else float(med)
            vals.append(float(num))
        x_raw = np.asarray(vals, dtype=float).reshape(1, -1)
        direct_pred = float(np.clip(np.asarray(cell["model"].predict(x_raw), dtype=float).ravel()[0], 0.01, 20.0))
        assert abs(pred_rate - direct_pred) < 1e-12


def test_non_degenerate_symbol_sensitive_offline_inference() -> None:
    """Offline inference across 2330, 2317, 2603 must be non-degenerate, well-ordered, and symbol-sensitive."""
    results = {sym: run_inference(sym, use_live_fetch=False) for sym in ("2330", "2317", "2603")}
    for sym, res in results.items():
        assert res["available"] is True, f"{sym} unavailable: {res.get('reason')}"
        assert res["status"] == "ok"
        assert res["rate_haircut"] == 1.0
        for h_key in ("1", "3", "5", "20"):
            h_data = res["horizons"][h_key]
            assert 0.01 < h_data["optimal_rate_pct"] < 20.0
            assert h_data["unadjusted_r_star"] == h_data["optimal_rate_pct"]
            s = h_data["strategies"]
            cons = s["conservative"]
            bal = s["balanced"]
            agg = s["aggressive"]
            assert 0.01 < cons["recommended_rate_pct"] <= bal["recommended_rate_pct"] <= agg["recommended_rate_pct"] < 20.0
            assert cons["expected_fill_rate"] >= bal["expected_fill_rate"] >= agg["expected_fill_rate"]

    # Symbol-sensitive: 2330, 2317, 2603 should not all collapse to identical 5-day r*
    r5_set = {results[sym]["horizons"]["5"]["optimal_rate_pct"] for sym in ("2330", "2317", "2603")}
    assert len(r5_set) >= 2, f"Expected symbol-sensitive rates, got {r5_set}"


def test_rate_haircut_lowers_rates_and_raises_fill_prob_consistently() -> None:
    """rate_haircut=0.90 must lower recommended rates, raise fill probabilities, and preserve unadjusted_r_star."""
    base = run_inference("2330", use_live_fetch=False, rate_haircut=1.0)
    adj = run_inference("2330", use_live_fetch=False, rate_haircut=0.90)
    assert base["available"] is True and adj["available"] is True
    assert adj["rate_haircut"] == 0.9

    for h_key in ("1", "3", "5", "20"):
        hb = base["horizons"][h_key]
        ha = adj["horizons"][h_key]
        assert ha["unadjusted_r_star"] == hb["optimal_rate_pct"]
        assert ha["optimal_rate_pct"] < hb["optimal_rate_pct"]
        assert abs(ha["optimal_rate_pct"] - round(hb["optimal_rate_pct"] * 0.9, 4)) <= 1e-3

        for sname in ("conservative", "balanced", "aggressive"):
            sb = hb["strategies"][sname]
            sa = ha["strategies"][sname]
            assert sa["recommended_rate_pct"] < sb["recommended_rate_pct"]
            assert sa["expected_fill_rate"] >= sb["expected_fill_rate"]
            # Verify exact annualized ER formula consistency: P(fill)*r - (1-P(fill))*2.0*(H/20)
            h_int = int(h_key)
            cost = 2.0 * (h_int / 20.0)
            expected_er = sa["expected_fill_rate"] * sa["recommended_rate_pct"] - (1.0 - sa["expected_fill_rate"]) * cost
            assert abs(sa["expected_return"] - expected_er) < 2e-3

    # Clamping bounds [0.50, 1.00]
    clamped_lo = run_inference("2330", use_live_fetch=False, rate_haircut=0.20)
    clamped_hi = run_inference("2330", use_live_fetch=False, rate_haircut=1.50)
    assert clamped_lo["rate_haircut"] == 0.5
    assert clamped_hi["rate_haircut"] == 1.0


def test_causal_zero_leakage_invariance() -> None:
    """Mutating future rows (> t) must not alter features at day t, while mutating day t must alter inference."""
    sbl, ohlcv, margin, mkt_margin = _make_synthetic_frames(40, seed=123)
    cutoff = 25

    panel_full = (
        ohlcv.merge(sbl, on=["trade_date", "symbol"], how="left")
        .merge(margin, on=["trade_date", "symbol"], how="left")
        .merge(mkt_margin, on="trade_date", how="left")
    )
    panel_mutated = panel_full.copy()
    panel_mutated.loc[cutoff:, "close"] = 9999.0
    panel_mutated.loc[cutoff:, "vwap_rate"] = 19.9
    panel_mutated.loc[cutoff:, "max_rate"] = 20.0
    panel_mutated.loc[cutoff:, "margin_balance"] = 999_999.0

    feat_orig = build_symbol_features(panel_full)
    feat_mut = build_symbol_features(panel_mutated)
    pd.testing.assert_frame_equal(
        feat_orig.iloc[:cutoff],
        feat_mut.iloc[:cutoff],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    # Confirm future tail actually changed so the test is non-trivial.
    assert not np.allclose(
        feat_orig.iloc[cutoff:]["last_valid_vwap_rate"].to_numpy(dtype=float),
        feat_mut.iloc[cutoff:]["last_valid_vwap_rate"].to_numpy(dtype=float),
        equal_nan=True,
    )

    # Inference on future-mutated frames sliced to [:cutoff] matches original [:cutoff]
    sbl_mut = sbl.copy()
    sbl_mut.loc[cutoff:, "vwap_rate"] = 19.9
    sbl_mut.loc[cutoff:, "max_rate"] = 20.0
    res_orig = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=sbl.iloc[:cutoff],
        ohlcv_df=ohlcv.iloc[:cutoff],
        margin_df=margin.iloc[:cutoff],
        market_margin_df=mkt_margin.iloc[:cutoff],
    )
    res_from_mut = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=sbl_mut.iloc[:cutoff],
        ohlcv_df=ohlcv.iloc[:cutoff],
        margin_df=margin.iloc[:cutoff],
        market_margin_df=mkt_margin.iloc[:cutoff],
    )
    assert res_orig["available"] is True
    assert res_orig["horizons"] == res_from_mut["horizons"]

    # Mutating day t (cutoff - 1) MUST change inference output (proves non-trivial sensitivity)
    sbl_day_t = sbl.iloc[:cutoff].copy()
    sbl_day_t.loc[sbl_day_t.index[-5:], "vwap_rate"] = 14.0
    sbl_day_t.loc[sbl_day_t.index[-5:], "max_rate"] = 16.0
    res_day_t = run_inference(
        "2330",
        use_live_fetch=False,
        sbl_df=sbl_day_t,
        ohlcv_df=ohlcv.iloc[:cutoff],
        margin_df=margin.iloc[:cutoff],
        market_margin_df=mkt_margin.iloc[:cutoff],
    )
    assert res_day_t["horizons"]["5"]["optimal_rate_pct"] != res_orig["horizons"]["5"]["optimal_rate_pct"]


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


def test_local_server_health_static_and_infer_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spin up local ThreadingHTTPServer on port 0 and verify /api/health, /, /api/infer?haircut=0.9, and 503."""
    with server._cache_lock:
        server._cache.clear()
    with server._model_status_lock:
        server._model_status.update({"ready": False, "model_version": None, "error": None})

    httpd = server.create_server(host="127.0.0.1", port=0, preload=False)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/infer?symbol=2330&live=0 lazy-loads models and updates /api/health model_ready=True
        with urllib.request.urlopen(f"{base}/api/infer?symbol=2330&live=0", timeout=10) as resp:
            assert resp.status == 200
            infer_full = json.loads(resp.read().decode("utf-8"))
            assert infer_full["available"] is True
            assert infer_full["rate_haircut"] == 1.0
            assert set(infer_full["horizons"].keys()) == {"1", "3", "5", "20"}
            assert set(infer_full["quantile_strategies"].keys()) == {"conservative", "balanced", "aggressive"}

        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["static_dir_exists"] is True
            assert health["model_ready"] is True
            assert health["training_enabled"] is False

        # 2. /api/infer?symbol=2330&live=0&haircut=0.9 uses distinct cache key and lowers rates
        with urllib.request.urlopen(f"{base}/api/infer?symbol=2330&live=0&haircut=0.9", timeout=10) as resp:
            assert resp.status == 200
            infer_hc = json.loads(resp.read().decode("utf-8"))
            assert infer_hc["available"] is True
            assert infer_hc["rate_haircut"] == 0.9
            assert infer_hc["cached"] is False
            assert infer_hc["horizons"]["5"]["optimal_rate_pct"] < infer_full["horizons"]["5"]["optimal_rate_pct"]

        # 3. Static index.html includes haircut selector
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "台股雙向借券出借利率計算機" in html
            assert "symbolInput" in html
            assert "haircutSelect" in html

        # 4. /api/infer missing symbol returns 200 with available=False
        with urllib.request.urlopen(f"{base}/api/infer?symbol=9999&live=0", timeout=5) as resp:
            assert resp.status == 200
            missing = json.loads(resp.read().decode("utf-8"))
            assert missing["available"] is False
            assert missing["reason"]

        # 5. Invalid symbol or invalid haircut returns 400
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/infer?symbol=../bad", timeout=5)
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as hc_exc:
            urllib.request.urlopen(f"{base}/api/infer?symbol=2330&haircut=abc", timeout=5)
        assert hc_exc.value.code == 400

        # 6. Unknown /api/train endpoint returns 404 (no training API)
        with pytest.raises(urllib.error.HTTPError) as train_exc:
            urllib.request.urlopen(f"{base}/api/train", timeout=5)
        assert train_exc.value.code == 404

        # 7. ModelLoadError returns HTTP 503
        with server._cache_lock:
            server._cache.clear()

        def _fake_model_fail(*args, **kwargs):
            return {
                "symbol": "2330",
                "available": False,
                "status": "error",
                "reason": "模型載入失敗：simulated",
                "horizons": {},
                "quantile_strategies": {},
                "model_version": None,
                "source": {"sbl": "none", "price": "none", "margin": "none", "model": "error"},
            }

        monkeypatch.setattr(server, "run_inference", _fake_model_fail)
        with pytest.raises(urllib.error.HTTPError) as err503:
            urllib.request.urlopen(f"{base}/api/infer?symbol=2330&live=0", timeout=5)
        assert err503.value.code == 503
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)


def test_history_1y_and_stance_overlap_empirical_payload() -> None:
    """Verify history_1y (OHLCV + Vol20 + SBL rate + SBL volume) and stance_overlap across horizons and haircut."""
    base = run_inference("2330", use_live_fetch=False, rate_haircut=1.0)
    adj = run_inference("2330", use_live_fetch=False, rate_haircut=0.90)
    assert base["available"] is True and adj["available"] is True

    # 1. history_1y validation
    h1y = base.get("history_1y")
    assert isinstance(h1y, list) and 20 <= len(h1y) <= 252
    dates = [row["date"] for row in h1y]
    assert dates == sorted(dates), "history_1y dates must be strictly sorted ascending"
    assert dates[-1] <= base["as_of_date"], "history_1y must be strictly <= as_of_date"

    valid_vol20 = 0
    positive_sbl_vol = 0
    for row in h1y:
        assert set(row.keys()) >= {
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "volatility_20d",
            "sbl_vwap_rate",
            "sbl_max_rate",
            "sbl_volume",
            "sbl_shares",
            "sbl_lots",
        }
        if row["open"] is not None and row["close"] is not None:
            assert row["high"] >= row["low"] > 0
        assert isinstance(row["volume"], int) and row["volume"] >= 0
        assert isinstance(row["sbl_volume"], int) and row["sbl_volume"] >= 0
        assert row["sbl_shares"] == row["sbl_volume"]
        assert row["sbl_lots"] >= 0.0
        if row["sbl_volume"] > 0:
            positive_sbl_vol += 1
        if row["volatility_20d"] is not None:
            assert np.isfinite(row["volatility_20d"]) and 0.0 <= row["volatility_20d"] <= 500.0
            valid_vol20 += 1
    assert valid_vol20 >= len(h1y) // 2, "Expected finite annualized 20D volatility across history_1y"
    assert positive_sbl_vol > 0, "Expected non-zero historical SBL traded volume on active SBL symbol 2330"

    # 2. stance_overlap validation across all 4 horizons + responsiveness to rate_haircut
    st_base = base.get("stance_overlap")
    st_adj = adj.get("stance_overlap")
    assert isinstance(st_base, dict) and set(st_base.keys()) == {"1", "3", "5", "20"}
    assert isinstance(st_adj, dict) and set(st_adj.keys()) == {"1", "3", "5", "20"}

    for h_key in ("1", "3", "5", "20"):
        sb = st_base[h_key]
        sa = st_adj[h_key]

        lb = sb["lender"]
        la = sa["lender"]
        assert lb["conservative"] <= lb["balanced"] <= lb["aggressive"]
        assert la["unadjusted_r_star"] == lb["r_star"]
        assert la["r_star"] < lb["r_star"]
        assert la["conservative"] < lb["conservative"]

        bb = sb["borrower"]
        assert 0.01 <= bb["bid_low"] <= bb["bid_mid"] <= bb["bid_high"] <= 20.0
        # Economic stance ordering: Borrower BID sits on the LEFT (lower), Lender ASK on the RIGHT (higher)
        assert bb["bid_low"] <= lb["conservative"]
        assert bb["bid_mid"] <= lb["r_star"]
        assert bb["bid_high"] <= lb["aggressive"]

        ob = sb["overlap"]
        oa = sa["overlap"]
        assert 0.0 <= ob["clearing_prob_at_r_star"] <= 1.0
        assert 0.0 <= oa["clearing_prob_at_r_star"] <= 1.0
        assert oa["clearing_prob_at_r_star"] >= ob["clearing_prob_at_r_star"]
        assert ob["overlap_low"] is not None and ob["overlap_high"] is not None
        assert ob["overlap_low"] <= lb["r_star"] <= ob["overlap_high"]
        assert abs((ob["overlap_high"] - ob["overlap_low"]) - ob["overlap_width"]) < 1e-3

        curve = sb["curve"]
        assert isinstance(curve, list) and len(curve) >= 20
        rates = [pt["rate"] for pt in curve]
        p_fills = [pt["p_fill"] for pt in curve]
        assert rates == sorted(rates)
        assert all(p_fills[i] >= p_fills[i + 1] - 1e-6 for i in range(len(p_fills) - 1))

    # Cross-symbol economic stance ordering across 2330, 2317, 2603 and all horizons
    for sym in ("2330", "2317", "2603"):
        sym_res = run_inference(sym, use_live_fetch=False, rate_haircut=1.0)
        assert sym_res["available"] is True
        for h_key in ("1", "3", "5", "20"):
            st = sym_res["stance_overlap"][h_key]
            L, B, O = st["lender"], st["borrower"], st["overlap"]
            assert B["bid_low"] <= B["bid_mid"] <= B["bid_high"]
            assert B["bid_low"] <= L["conservative"]
            assert B["bid_mid"] <= L["r_star"]
            assert B["bid_high"] <= L["aggressive"]
            assert O["overlap_low"] is not None and O["overlap_high"] is not None
            assert O["overlap_low"] <= L["r_star"] <= O["overlap_high"]

