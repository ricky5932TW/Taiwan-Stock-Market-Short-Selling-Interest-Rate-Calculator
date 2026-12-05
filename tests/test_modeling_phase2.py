"""Phase 2 modeling tests: metrics, compression, calibration, export parity (MODL-01..04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbl_calc.modeling import calibration, metrics, models
from sbl_calc.modeling.export import load_and_predict, train_and_export
from sbl_calc.modeling.experiment import ExperimentConfig, run_experiment


def test_pinball_loss_shapes() -> None:
    y = np.array([1.0, 2.0, 3.0])
    yhat = np.array([1.0, 2.0, 3.0])
    # Perfect prediction -> zero pinball at any level.
    assert metrics.pinball_loss(y, yhat, 0.5) == pytest.approx(0.0)
    # Known asymmetric case.
    y = np.array([0.0])
    yhat = np.array([1.0])
    # q=0.5: max(0.5*-1, -0.5*-1)=0.5
    assert metrics.pinball_loss(y, yhat, 0.5) == pytest.approx(0.5)
    # q=0.9 over-prediction penalised less: max(0.9*-1, -0.1*-1)=0.1
    assert metrics.pinball_loss(y, yhat, 0.9) == pytest.approx(0.1)


def test_quantile_crossing_rate() -> None:
    # Monotone rows -> 0 crossing.
    good = np.array([[1.0, 2.0, 3.0], [0.0, 0.5, 1.0]])
    assert metrics.quantile_crossing_rate(good) == 0.0
    # One crossing row out of two.
    bad = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert metrics.quantile_crossing_rate(bad) == pytest.approx(0.5)


def test_calibration_error_perfect() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    # Quantile predictions equal to true quantiles -> coverage ~ nominal.
    q = 0.5
    yhat = np.full_like(y, np.quantile(y, q))
    cov = metrics.empirical_coverage(y, yhat, q)
    assert cov == pytest.approx(q, abs=0.05)
    assert metrics.calibration_error(y, yhat, q) < 0.05


def test_compression_methods_fit_predict() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 8))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=200)
    for method in ("none", "pca", "pls"):
        m = models.build_model(base_model="linear", method=method)
        m.fit(X, y)
        pred = np.asarray(m.predict(X), dtype=float)
        assert pred.shape == (200,)
        # Linear should recover the signal well on train.
        assert metrics.r2_score(y, pred) > 0.8


def test_quantile_ensemble_monotone_repair() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] + rng.normal(scale=0.5, size=300)
    ens = models.QuantileRegressorEnsemble(quantiles=(0.1, 0.5, 0.9), alpha=1e-3)
    ens.fit(X, y)
    qpred = ens.predict(X)
    assert qpred.shape == (300, 3)
    # apply_offsets enforces monotone non-decreasing quantiles.
    repaired = calibration.apply_offsets(qpred[:, 1], np.array([-1.0, 0.0, 1.0]))
    assert np.all(np.diff(repaired, axis=1) >= -1e-9)


def test_joint_vs_single_calibration_alignment() -> None:
    rng = np.random.default_rng(3)
    yt = {1: rng.normal(size=400), 5: rng.normal(size=400)}
    qp = {
        1: np.column_stack([np.full(400, -1.0), np.zeros(400), np.ones(400)]),
        5: np.column_stack([np.full(400, -1.0), np.zeros(400), np.ones(400)]),
    }
    ev = calibration.evaluate_calibration(yt, qp, (0.1, 0.5, 0.9))
    assert "pooled" in ev and "per_horizon" in ev
    assert ev["pooled"]["crossing_rate"] == 0.0


def _make_synthetic_panel() -> tuple[pd.DataFrame, list[str]]:
    dates = pd.bdate_range("2023-01-02", periods=120).strftime("%Y-%m-%d").tolist()
    symbols = ["AAA", "BBB"]
    rows = []
    for sym in symbols:
        base = 100.0
        for i, d in enumerate(dates):
            has = 1.0 if i % 3 != 0 else 0.0
            rate = 1.5 + 0.1 * np.sin(i) if has else np.nan
            rows.append(
                {
                    "trade_date": d,
                    "symbol": sym,
                    "open": base,
                    "high": base + 1,
                    "low": base - 1,
                    "close": base,
                    "volume": 1000 + i,
                    "market": "TWSE",
                    "asset_type": "stock",
                    "vwap_rate": rate,
                    "max_rate": rate,
                    "min_rate": rate,
                    "median_rate": rate,
                    "p75_rate": rate,
                    "p90_rate": rate,
                    "total_shares": (100 * i) if has else 0,
                    "trade_count": 1 if has else 0,
                    "has_rate_outlier": False,
                    "margin_balance": 5000.0 + i,
                    "short_sale_balance": 100.0,
                    "market_margin_balance_bn": 3000.0 + i,
                    "days_since_last_trade": 0.0,
                    "target_max_rate_1": (1.6 + 0.01 * i) if i < 118 else np.nan,
                    "target_has_fill_1": 1.0 if i < 118 else np.nan,
                    "target_max_rate_5": (1.7 + 0.01 * i) if i < 114 else np.nan,
                    "target_has_fill_5": 1.0 if i < 114 else np.nan,
                }
            )
            base += 0.2
    df = pd.DataFrame(rows)
    # Minimal feature columns the runner expects.
    for w in (5, 20):
        df[f"sbl_active_ratio_{w}d"] = 0.5
        df[f"sbl_vwap_mean_{w}d"] = 1.5
    return df, dates


def test_run_experiment_end_to_end(tmp_path: Path) -> None:
    df, dates = _make_synthetic_panel()
    ft_path = tmp_path / "features_targets.parquet"
    df.to_parquet(ft_path, index=False)

    # Build a tiny splits file with one fold.
    from sbl_calc.splits.walk_forward import WalkForwardFold, save_walk_forward_splits

    folds = [
        WalkForwardFold(
            fold_id=0,
            mode="expanding",
            train_start=dates[0],
            train_end=dates[59],
            embargo_start=dates[60],
            embargo_end=dates[79],
            val_start=dates[80],
            val_end=dates[99],
            embargo_days=20,
            train_days=60,
            val_days=20,
        )
    ]
    splits_path = tmp_path / "splits.json"
    save_walk_forward_splits(folds, splits_path)

    exp = ExperimentConfig(
        lookback_windows=(5, 20),
        horizons=(1, 5),
        base_models=("linear",),
        compression_methods=("none",),
    )
    results = run_experiment(
        ft_path, splits_path, tmp_path / "results.json", exp
    )
    assert results["folds"] == 1
    assert len(results["point_results"]) >= 1
    assert "by_model" in results["point_summary"]

    # Export + standalone inference parity.
    manifest = train_and_export(
        ft_path, splits_path, tmp_path / "results.json", tmp_path / "bundle.joblib", exp
    )
    assert manifest["cells"]
    key = manifest["cells"][0]
    lb, h = key.split("_")
    lookback = int(lb[1:])
    horizon = int(h[1:])
    # Inference on one symbol's feature frame reproduces a finite prediction.
    sym_df = df[df["symbol"] == "AAA"].reset_index(drop=True)
    pred = load_and_predict(tmp_path / "bundle.joblib", sym_df, lookback, horizon)
    assert pred.shape[0] == len(sym_df)
    assert np.all(np.isfinite(pred))