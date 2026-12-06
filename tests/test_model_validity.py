"""Model-validity evaluation tests (EVAL-01).

Covers:
- Walk-Forward split + three baselines on the (lookback, horizon) grid
- Pinball loss heatmap + calibration/PIT figures
- Feature attribution (compression before/after)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbl_calc.splits.walk_forward import WalkForwardFold, save_walk_forward_splits

from eval import pinball_loss as _pl
from eval.model_validity import (
    LOOKBACK_WINDOWS,
    HORIZONS,
    evaluate_cell,
    evaluate_grid,
)
from eval.baselines import all_baselines
from eval.calibration import calibration_curve, pit_histogram
from eval.feature_attribution import permutation_importance, shap_values
from eval.plots import (
    heatmap,
    calibration_curve as plot_calibration,
    pit_histogram as plot_pit,
    feature_attribution_comparison,
)


def _make_synthetic_panel(dates, symbols=("AAA", "BBB")):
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
                    "total_shares": (100 * i) if has else 0,
                    "trade_count": 1 if has else 0,
                    "has_rate_outlier": False,
                    "margin_balance": 5000.0 + i,
                    "short_sale_balance": 100.0,
                    "market_margin_balance_bn": 3000.0 + i,
                    "sbl_has_trade": int(has),
                    "last_valid_vwap_rate": rate if has else np.nan,
                    "last_valid_max_rate": rate if has else np.nan,
                    "days_since_last_trade": 0.0,
                    "log_return_1d": 0.0,
                    "true_range_pct": 0.0,
                    "margin_to_vol_ratio": 1.0,
                    "target_max_rate_1": (1.6 + 0.01 * i) if i < len(dates) - 1 else np.nan,
                    "target_has_fill_1": 1.0 if i < len(dates) - 1 else np.nan,
                    "target_max_rate_3": (1.7 + 0.01 * i) if i < len(dates) - 3 else np.nan,
                    "target_has_fill_3": 1.0 if i < len(dates) - 3 else np.nan,
                    "target_max_rate_5": (1.7 + 0.01 * i) if i < len(dates) - 5 else np.nan,
                    "target_has_fill_5": 1.0 if i < len(dates) - 5 else np.nan,
                    "target_max_rate_20": (1.8 + 0.01 * i) if i < len(dates) - 20 else np.nan,
                    "target_has_fill_20": 1.0 if i < len(dates) - 20 else np.nan,
                }
            )
            base += 0.2
    df = pd.DataFrame(rows)
    for w in (5, 20, 60, 120, 240):
        df[f"sbl_active_ratio_{w}d"] = 0.5
        df[f"sbl_vwap_mean_{w}d"] = 1.5
        df[f"sbl_vwap_std_{w}d"] = 0.1
        df[f"sbl_vwap_q50_{w}d"] = 1.5
        df[f"sbl_vwap_q75_{w}d"] = 1.6
        df[f"sbl_vwap_q90_{w}d"] = 1.7
        df[f"sbl_max_rate_{w}d"] = 1.6
        df[f"ret_log_{w}d"] = 0.0
        df[f"realized_vol_ann_{w}d"] = 0.2
        df[f"parkinson_vol_ann_{w}d"] = 0.2
        df[f"atr_pct_{w}d"] = 0.01
        df[f"volume_log_mean_{w}d"] = 7.0
        df[f"margin_bal_chg_{w}d"] = 0.0
        df[f"margin_to_vol_{w}d"] = 1.0
        df[f"market_margin_chg_{w}d"] = 0.0
    return df


def _make_folds(dates, n_folds=3, train_days=60, val_days=20, embargo_days=20):
    folds = []
    step = val_days
    train_end_pos = train_days - 1
    for fid in range(n_folds):
        embargo_start_pos = train_end_pos + 1
        embargo_end_pos = train_end_pos + embargo_days
        val_start_pos = embargo_end_pos + 1
        val_end_pos = val_start_pos + val_days - 1
        if val_end_pos >= len(dates):
            break
        folds.append(
            WalkForwardFold(
                fold_id=fid,
                mode="expanding",
                train_start=dates[0],
                train_end=dates[train_end_pos],
                embargo_start=dates[embargo_start_pos],
                embargo_end=dates[embargo_end_pos],
                val_start=dates[val_start_pos],
                val_end=dates[val_end_pos],
                embargo_days=embargo_days,
                train_days=train_end_pos - 0 + 1,
                val_days=val_days,
            )
        )
        train_end_pos += step
    return folds


@pytest.fixture
def panel_data():
    dates = pd.bdate_range("2023-01-02", periods=200).strftime("%Y-%m-%d").tolist()
    return _make_synthetic_panel(dates), dates


@pytest.fixture
def folds(panel_data):
    _, dates = panel_data
    return _make_folds(dates)


def _build_bundle(df):
    """Build an in-memory Phase-2-style bundle with one fitted linear model per cell."""
    from sbl_calc.modeling.models import build_model

    bundle = {"cells": {}}
    for lb in LOOKBACK_WINDOWS:
        for h in HORIZONS:
            key = f"L{lb}_H{h}"
            m = build_model(base_model="linear", method="none")
            feats = [f"sbl_active_ratio_{lb}d", f"sbl_vwap_mean_{lb}d"]
            tcol = f"target_max_rate_{h}"
            fcol = f"target_has_fill_{h}"
            mask = df[fcol].to_numpy() == 1.0
            mask &= np.isfinite(df[tcol].to_numpy(dtype=float))
            X = (
                df.loc[mask, feats]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            y = df.loc[mask, tcol].to_numpy(dtype=float)
            if len(y) > 0:
                m.fit(X, y)
            bundle["cells"][key] = {
                "lookback": lb,
                "horizon": h,
                "feature_columns": feats,
                "medians": {},
                "model": m,
                "scaler": None,
            }
    return bundle


def test_walkforward_and_baselines(panel_data, folds):
    """Strict Walk-Forward split + three baselines produce valid Pinball losses."""
    df, _ = panel_data
    lookback, horizon = 5, 1
    tcol = f"target_max_rate_{horizon}"
    fcol = f"target_has_fill_{horizon}"

    fold = folds[0]
    train_df = df[(df["trade_date"] >= fold.train_start) & (df["trade_date"] <= fold.train_end)]
    val_df = df[(df["trade_date"] >= fold.val_start) & (df["trade_date"] <= fold.val_end)]
    assert not train_df.empty and not val_df.empty

    bases = all_baselines(train_df, val_df, tcol, fcol)
    for name in ("naive_persistence", "rolling_quantile", "target_shuffling"):
        assert name in bases
        assert np.isfinite(bases[name]["pinball_mean"]), f"{name} pinball not finite"

    bundle = _build_bundle(df)
    cell_model = bundle["cells"][f"L{lookback}_H{horizon}"]["model"]
    probe_x = np.array([[0.5, 1.5], [0.8, 2.0]])
    orig_pred = np.asarray(cell_model.predict(probe_x), dtype=float).copy()
    result = evaluate_cell(bundle, df, folds, lookback, horizon)
    # Bundle model must NOT be mutated in-place by evaluate_cell.
    after_pred = np.asarray(cell_model.predict(probe_x), dtype=float)
    np.testing.assert_allclose(orig_pred, after_pred)
    assert "rows" in result
    assert len(result["rows"]) >= 1
    for row in result["rows"]:
        assert np.isfinite(row["model_pinball"])
        assert np.isfinite(row["naive_persistence_improvement"])
        assert np.isfinite(row["rolling_quantile_improvement"])
        assert np.isfinite(row["target_shuffling_improvement"])


def test_pinball_heatmap_and_calibration(panel_data, folds, tmp_path):
    """Improvement heatmap has 5x4 cells; calibration/PIT use OOF predictions."""
    df, _ = panel_data
    bundle = _build_bundle(df)

    # Write temp parquet + splits file.
    ft_path = tmp_path / "features_targets.parquet"
    df.to_parquet(ft_path, index=False)
    splits_path = tmp_path / "splits.json"
    save_walk_forward_splits(folds, splits_path)

    # Evaluate the full grid directly.
    grid = evaluate_grid(bundle, df, splits_path)
    heatmap_df = grid["heatmap"]
    assert heatmap_df.shape == (len(LOOKBACK_WINDOWS), len(HORIZONS)), heatmap_df.shape
    assert heatmap_df.index.tolist() == list(LOOKBACK_WINDOWS)
    assert heatmap_df.columns.tolist() == list(HORIZONS)

    # Calibration curve & PIT on true 5-quantile (N, 5) OOF predictions.
    rng = np.random.default_rng(42)
    y_synth = rng.normal(loc=2.0, scale=0.8, size=2000)
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    z_vals = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816])
    q_preds = 2.0 + 0.8 * z_vals[None, :] + rng.normal(0.0, 0.02, size=(len(y_synth), 5))
    q_preds = np.sort(q_preds, axis=1)

    cal = calibration_curve(y_synth, q_preds, quantiles=quantiles)
    assert cal["n_levels"] == 5
    assert cal["crossing_rate"] == 0.0
    assert cal["mean_calibration_error"] < 0.05
    coverages = [lvl["coverage"] for lvl in cal["per_level"]]
    assert all(coverages[i] < coverages[i + 1] for i in range(4))

    pit = pit_histogram(y_synth, q_preds, quantiles=quantiles, n_bins=10)
    assert pit["n"] == len(y_synth)
    assert pit["crossing_rate"] == 0.0
    assert len(pit["counts"]) == 10
    assert all(c > 0 for c in pit["counts"]), f"Degenerate PIT bins: {pit['counts']}"

    # Crossings must be detected, not silently sorted away.
    crossed = q_preds.copy()
    q0_old = crossed[:100, 0].copy()
    crossed[:100, 0] = crossed[:100, 1] + 0.5
    crossed[:100, 1] = q0_old
    cal_crossed = calibration_curve(y_synth, crossed, quantiles=quantiles)
    assert cal_crossed["crossing_rate"] == pytest.approx(100 / len(y_synth), abs=1e-6)
    pit_crossed = pit_histogram(y_synth, crossed, quantiles=quantiles)
    assert pit_crossed["crossing_rate"] == pytest.approx(100 / len(y_synth), abs=1e-6)
    assert pit_crossed["n"] == len(y_synth) - 100

    # CSV output via pinball_loss writer.
    out_csv = tmp_path / "model_validity.csv"
    written = _pl.write_heatmap_csv(grid["heatmap"], out_csv)
    assert written.exists()
    csv_df = pd.read_csv(out_csv, index_col=0)
    assert csv_df.shape == (len(LOOKBACK_WINDOWS), len(HORIZONS))


def test_feature_attribution(panel_data, folds):
    """Feature attribution outputs with same seed; compression comparison runs."""
    df, _ = panel_data
    lookback, horizon = 5, 1

    from sbl_calc.modeling.models import build_model

    model = build_model(base_model="linear", method="none")
    X = np.random.default_rng(0).normal(size=(100, 2))
    y = X[:, 0] * 2.0 + np.random.default_rng(1).normal(scale=0.1, size=100)
    model.fit(X, y)

    feat_names = ["sbl_active_ratio_5d", "sbl_vwap_mean_5d"]
    pi = permutation_importance(model, X, y, feat_names)
    assert "feature_importances" in pi
    assert len(pi["feature_importances"]) == 2
    assert pi["feature_importances"][0]["rank"] == 1
    assert pi["baseline_score"] != 0.0

    shap = shap_values(model, X, feat_names)
    assert "shap_values" in shap
    assert shap["method"] == "permutation_importance_proxy"

    # Compression comparison returns per-method leak-free OOF results.
    from eval.feature_attribution import compare_compression

    result = compare_compression(df, folds, lookback, horizon, compression_methods=("none", "pca"))
    assert "none" in result
    assert "pca" in result
    assert result["none"]["n_folds"] >= 1
    assert np.isfinite(result["none"]["oof_mae"])


def test_plots_output(tmp_path):
    """Plot functions produce valid figure files."""
    hm_path = tmp_path / "heatmap.png"
    cal_path = tmp_path / "calibration.png"
    pit_path = tmp_path / "pit.png"
    fa_path = tmp_path / "feature_attribution.png"

    heatmap_df = pd.DataFrame(
        np.random.default_rng(0).normal(0, 0.3, size=(5, 4)),
        index=list(LOOKBACK_WINDOWS),
        columns=list(HORIZONS),
    )
    heatmap(heatmap_df, hm_path)
    assert hm_path.exists() and hm_path.stat().st_size > 0

    per_level = [
        {"quantile": q, "coverage": q + 0.01, "calibration_error": 0.01}
        for q in (0.1, 0.5, 0.9)
    ]
    plot_calibration(per_level, 0.01, cal_path)
    assert cal_path.exists() and cal_path.stat().st_size > 0

    plot_pit(
        {"counts": [10] * 10, "bin_edges": [i / 10 for i in range(11)], "n": 100},
        pit_path,
    )
    assert pit_path.exists() and pit_path.stat().st_size > 0

    before = {
        "feature_importances": [
            {"feature": "a", "importance": 0.5},
            {"feature": "b", "importance": 0.3},
        ]
    }
    after = {
        "feature_importances": [
            {"feature": "a", "importance": 0.4},
            {"feature": "b", "importance": 0.35},
        ]
    }
    feature_attribution_comparison(before, after, fa_path)
    assert fa_path.exists() and fa_path.stat().st_size > 0
