"""Phase 2 modeling tests: metrics, compression, calibration, export parity (MODL-01..04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbl_calc.modeling import baselines, calibration, metrics, models
from sbl_calc.modeling.export import load_and_predict, train_and_export
from sbl_calc.modeling.experiment import ExperimentConfig, _aggregate_point, run_experiment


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

    # Export + standalone inference exact parity (no double-scaling).
    import joblib

    manifest = train_and_export(
        ft_path, splits_path, tmp_path / "results.json", tmp_path / "bundle.joblib", exp
    )
    assert manifest["cells"]
    assert manifest["train_end"] == folds[-1].train_end
    assert "best_lookback_per_horizon" in manifest
    assert set(manifest["best_lookback_per_horizon"].keys()) == {"1", "5"}

    bundle = joblib.load(tmp_path / "bundle.joblib")
    key = manifest["cells"][0]
    lb, h = key.split("_")
    lookback = int(lb[1:])
    horizon = int(h[1:])
    sym_df = df[df["symbol"] == "AAA"].reset_index(drop=True)
    pred = load_and_predict(tmp_path / "bundle.joblib", sym_df, lookback, horizon)
    assert pred.shape[0] == len(sym_df)
    assert np.all(np.isfinite(pred))

    # Strict parity with model.predict(X_imputed) directly.
    cell = bundle["cells"][key]
    feats = cell["feature_columns"]
    x_imp = sym_df[feats].apply(pd.to_numeric, errors="coerce").copy()
    for col in feats:
        med = cell["medians"].get(col)
        x_imp[col] = x_imp[col].fillna(0.0 if med is None else med).fillna(0.0)
    direct_pred = np.asarray(cell["model"].predict(x_imp.to_numpy(dtype=float)), dtype=float)
    np.testing.assert_allclose(pred, direct_pred, rtol=1e-12, atol=1e-12)

    # OOF predictions parquet is written and contains point + 5-quantile columns.
    oof_path = Path(results["oof_predictions_path"])
    assert oof_path.is_file()
    oof_df = pd.read_parquet(oof_path)
    assert not oof_df.empty
    for col in ("fold_id", "trade_date", "symbol", "lookback", "horizon", "y_true", "point_pred", "q10", "q50", "q90"):
        assert col in oof_df.columns
    # calib_mode == "none" must NOT collapse all 5 quantiles to q50.
    assert np.any(np.abs(oof_df["q90_none"] - oof_df["q10_none"]) > 1e-6)
    # Canonical q10..q90 and all calibrated modes must have 0% quantile crossing.
    for suffix in ("", "_none", "_single", "_joint"):
        q_cols = [f"{p}{suffix}" for p in ("q10", "q25", "q50", "q75", "q90")]
        assert metrics.quantile_crossing_rate(oof_df[q_cols].to_numpy(dtype=float)) == 0.0


def test_best_per_cell_uses_fold_averaged_pinball() -> None:
    """best_per_cell must average across folds before selecting idxmin, not pick one lucky fold."""
    point_df = pd.DataFrame(
        [
            # Model A: lucky on fold 0 (0.10), terrible on folds 1 & 2 (mean = 1.37)
            {"fold_id": 0, "lookback": 20, "horizon": 1, "base_model": "mlp", "compression": "none", "pinball_q50": 0.10, "r2": 0.8, "mae": 0.2},
            {"fold_id": 1, "lookback": 20, "horizon": 1, "base_model": "mlp", "compression": "none", "pinball_q50": 2.00, "r2": -1.0, "mae": 4.0},
            {"fold_id": 2, "lookback": 20, "horizon": 1, "base_model": "mlp", "compression": "none", "pinball_q50": 2.00, "r2": -1.0, "mae": 4.0},
            # Model B: consistently solid across all 3 folds (mean = 0.50)
            {"fold_id": 0, "lookback": 20, "horizon": 1, "base_model": "linear", "compression": "pca", "pinball_q50": 0.50, "r2": 0.6, "mae": 1.0},
            {"fold_id": 1, "lookback": 20, "horizon": 1, "base_model": "linear", "compression": "pca", "pinball_q50": 0.50, "r2": 0.6, "mae": 1.0},
            {"fold_id": 2, "lookback": 20, "horizon": 1, "base_model": "linear", "compression": "pca", "pinball_q50": 0.50, "r2": 0.6, "mae": 1.0},
        ]
    )
    summary = _aggregate_point(point_df)
    winner = summary["best_per_cell"][0]
    assert winner["best_model"] == "linear"
    assert winner["best_compression"] == "pca"
    assert winner["pinball_q50"] == pytest.approx(0.50)
    assert winner["r2"] == pytest.approx(0.60)


def test_rolling_historical_quantile_alignment_and_zero_lookahead() -> None:
    """Verify rolling baseline aligns indices properly across symbols and shifts by H."""
    dates = pd.bdate_range("2023-01-02", periods=40).strftime("%Y-%m-%d").tolist()
    rows = []
    # Two symbols with very different constant rate levels (1.0 vs 10.0) in interleaved order.
    for d in dates:
        rows.append({"trade_date": d, "symbol": "LOW", "target_max_rate_5": 1.0, "target_has_fill_5": 1.0})
        rows.append({"trade_date": d, "symbol": "HIGH", "target_max_rate_5": 10.0, "target_has_fill_5": 1.0})
    df = pd.DataFrame(rows)
    train_df = df[df["trade_date"] < dates[25]].copy()
    val_df = df[df["trade_date"] >= dates[25]].copy()

    # Exact alignment across symbols -> zero pinball loss on constant-rate symbols.
    res = baselines.rolling_historical_quantile_pinball(
        train_df, val_df, "target_max_rate_5", "target_has_fill_5", quantile=0.5, window=20, horizon=5
    )
    assert res["pinball_mean"] == pytest.approx(0.0, abs=1e-12)

    # Zero lookahead for H=5: a jump at val_df row t-1 (within H=5) must NOT leak into row t's prediction.
    val_jump = val_df.copy()
    # Set LOW rate to 100.0 only on the last 5 val dates; the first of those 5 dates should still predict 1.0,
    # and the second (only 1 step after the jump, < H=5) must ALSO still predict 1.0!
    jump_dates = set(dates[35:])
    val_jump.loc[(val_jump["symbol"] == "LOW") & (val_jump["trade_date"].isin(jump_dates)), "target_max_rate_5"] = 100.0
    # Score only on dates[36] (1 day after jump started, so shift(5) must still see 1.0, not 100.0)
    # Check by comparing prediction with a version where dates[35:] were not jumped before dates[36]:
    val_only_35_36 = val_jump[val_jump["trade_date"].isin([dates[35], dates[36]])].copy()
    res_jump = baselines.rolling_historical_quantile_pinball(
        train_df, val_only_35_36, "target_max_rate_5", "target_has_fill_5", quantile=0.5, window=20, horizon=5
    )
    # On LOW (2 rows, true=100, pred=1.0 -> abs err=99, pinball50=49.5) and HIGH (2 rows, err=0) -> mean=24.75
    assert res_jump["pinball_mean"] == pytest.approx(24.75, abs=1e-9)


def test_naive_persistence_uses_max_rate_and_target_shuffling_uses_y_pred() -> None:
    """naive_persistence matches target_max_rate_* with last_valid_max_rate; target_shuffling accepts y_pred."""
    train_df = pd.DataFrame(
        {"target_max_rate_1": [5.0, 5.0, 5.0], "target_has_fill_1": [1.0, 1.0, 1.0]}
    )
    val_df = pd.DataFrame(
        {
            "target_max_rate_1": [2.0, 4.0, 6.0, 8.0],
            "target_has_fill_1": [1.0, 1.0, 1.0, 1.0],
            "last_valid_max_rate": [2.0, 4.0, 6.0, 8.0],
            "last_valid_vwap_rate": [0.5, 0.5, 0.5, 0.5],
        }
    )
    naive_res = baselines.naive_persistence_pinball(
        val_df, "target_max_rate_1", "target_has_fill_1", (0.5,), train_df=train_df
    )
    assert naive_res["pinball_mean"] == pytest.approx(0.0, abs=1e-12)

    # Perfect y_pred has 0 loss unshuffled, but strictly > 0 loss when target is shuffled.
    y_pred = np.array([2.0, 4.0, 6.0, 8.0])
    shuf_res = baselines.target_shuffling_pinball(
        train_df, val_df, "target_max_rate_1", "target_has_fill_1", (0.5,), seed=42, y_pred=y_pred
    )
    assert shuf_res["pinball_mean"] > 0.0


def test_multi_horizon_pinball_loss_uses_all_quantile_columns() -> None:
    """2-D y_pred must score each column j against quantiles[j], not reuse only the median."""
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    # Exact per-quantile predictions vs constant-median predictions.
    q_mat = np.column_stack([np.full_like(y, np.quantile(y, q)) for q in qs])
    med_only = np.column_stack([np.full_like(y, np.quantile(y, 0.5)) for _ in qs])
    pb_full = metrics.multi_horizon_pinball_loss(y, q_mat, qs)
    pb_med = metrics.multi_horizon_pinball_loss(y, med_only, qs)
    assert pb_full["pinball_mean"] < pb_med["pinball_mean"]
    for j, q in enumerate(qs):
        assert pb_full[f"pinball_q{q:g}"] == pytest.approx(
            metrics.pinball_loss(y, q_mat[:, j], q)
        )


def test_cqr_calibration_preserves_heteroscedastic_spread_and_zero_crossing() -> None:
    """Fix #3: 2-D CQR residual calibration preserves feature-dependent spread and has 0% crossing."""
    rng = np.random.default_rng(7)
    n = 2000
    x = rng.uniform(0.5, 4.0, size=n)
    # Strongly heteroscedastic base quantile predictions: spread scales linearly with x.
    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    z = np.array([-1.28, -0.67, 0.0, 0.67, 1.28])
    base_q_cal = 2.0 + x[:, None] * z[None, :]
    y_cal = 2.0 + x * rng.normal(size=n) + 1.0  # shifted upward by +1.0

    res_2d = {1: y_cal[:, None] - base_q_cal, 5: y_cal[:, None] - base_q_cal}
    single_off = calibration.calibrate_single_horizon(res_2d, qs)
    joint_off = calibration.calibrate_joint_horizon(res_2d, qs)

    # Offsets should be close to +1.0 across quantiles (correcting the shift).
    assert np.all(single_off[1] > 0.6)
    assert np.all(joint_off > 0.6)

    cal_single = calibration.apply_offsets(base_q_cal, single_off[1])
    cal_joint = calibration.apply_offsets(base_q_cal, joint_off)
    assert metrics.quantile_crossing_rate(cal_single) == 0.0
    assert metrics.quantile_crossing_rate(cal_joint) == 0.0
    assert metrics.mean_calibration_error(y_cal, cal_single, qs) < 0.02

    # Heteroscedastic spread std(q90 - q10) must be preserved (not collapsed to ~0).
    base_spread_std = float(np.std(base_q_cal[:, -1] - base_q_cal[:, 0]))
    single_spread_std = float(np.std(cal_single[:, -1] - cal_single[:, 0]))
    joint_spread_std = float(np.std(cal_joint[:, -1] - cal_joint[:, 0]))
    assert single_spread_std == pytest.approx(base_spread_std, rel=0.05)
    assert joint_spread_std == pytest.approx(base_spread_std, rel=0.05)


def test_train_and_export_excludes_pre_train_start_warmup_from_medians(tmp_path: Path) -> None:
    """Fix #4: train_and_export filters >= folds[0].train_start so warmup rows never pollute medians."""
    import joblib
    from sbl_calc.splits.walk_forward import WalkForwardFold, save_walk_forward_splits

    df, dates = _make_synthetic_panel()
    # Fold starts at dates[20]; rows in dates[0..19] are pre-SBL warmup.
    folds = [
        WalkForwardFold(
            fold_id=0,
            mode="expanding",
            train_start=dates[20],
            train_end=dates[79],
            embargo_start=dates[80],
            embargo_end=dates[99],
            val_start=dates[100],
            val_end=dates[115],
            embargo_days=20,
            train_days=60,
            val_days=16,
        )
    ]
    splits_path = tmp_path / "splits.json"
    save_walk_forward_splits(folds, splits_path)

    # Pollute pre-warmup rows with extreme feature values and 0 fills.
    df_polluted = df.copy()
    pre_mask = df_polluted["trade_date"] < dates[20]
    df_polluted.loc[pre_mask, "sbl_active_ratio_5d"] = 9999.0
    df_polluted.loc[pre_mask, "sbl_vwap_mean_5d"] = 9999.0
    df_polluted.loc[pre_mask, "target_has_fill_1"] = 0.0
    df_polluted.loc[pre_mask, "target_max_rate_1"] = np.nan

    ft_clean = tmp_path / "clean.parquet"
    ft_polluted = tmp_path / "polluted.parquet"
    df[df["trade_date"] >= dates[20]].to_parquet(ft_clean, index=False)
    df_polluted.to_parquet(ft_polluted, index=False)

    exp = ExperimentConfig(
        lookback_windows=(5,),
        horizons=(1,),
        base_models=("linear",),
        compression_methods=("none",),
    )
    run_experiment(ft_clean, splits_path, tmp_path / "res_clean.json", exp)
    run_experiment(ft_polluted, splits_path, tmp_path / "res_polluted.json", exp)

    m_clean = train_and_export(
        ft_clean, splits_path, tmp_path / "res_clean.json", tmp_path / "b_clean.joblib", exp
    )
    m_polluted = train_and_export(
        ft_polluted, splits_path, tmp_path / "res_polluted.json", tmp_path / "b_polluted.joblib", exp
    )
    assert m_polluted["train_start"] == folds[0].train_start
    assert m_polluted["train_end"] == folds[-1].train_end

    b_clean = joblib.load(tmp_path / "b_clean.joblib")
    b_polluted = joblib.load(tmp_path / "b_polluted.joblib")
    med_clean = b_clean["cells"]["L5_H1"]["medians"]
    med_polluted = b_polluted["cells"]["L5_H1"]["medians"]
    for col in ("sbl_active_ratio_5d", "sbl_vwap_mean_5d"):
        assert med_polluted[col] == pytest.approx(med_clean[col], abs=1e-12)
        assert med_polluted[col] < 10.0