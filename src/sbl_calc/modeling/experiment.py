"""Walk-Forward experiment runner for Phase 2 (MODL-01..04).

Consumes ``features_targets.parquet`` + ``walk_forward_splits.json`` produced by the
Phase 1 pipeline and runs, per fold and per (lookback, horizon) cell:

* point models: Linear / KNN / MLP, each with compression in {none, pca, pls}
  (MODL-01, MODL-02), scored by R^2, MAE and pinball loss at the median;
* a joint multi-horizon QuantileRegressor ensemble with single- vs joint-horizon
  residual calibration (MODL-03), scored by joint pinball loss, quantile crossing
  rate and mean calibration error.

The runner is deterministic and leakage-safe: every model and reducer is fit on the
fold's training rows only; validation rows are used solely for scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.cache import atomic_write_json
from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS, PipelineConfig
from sbl_calc.modeling.baselines import (
    naive_persistence_pinball,
    rolling_historical_quantile_pinball,
    target_shuffling_pinball,
)
from sbl_calc.modeling.calibration import (
    apply_offsets,
    calibrate_joint_horizon,
    calibrate_single_horizon,
    evaluate_calibration,
)
from sbl_calc.modeling.metrics import (
    DEFAULT_QUANTILES,
    mae,
    multi_horizon_pinball_loss,
    r2_score,
)
from sbl_calc.modeling.models import BASE_MODELS, build_model, QuantileRegressorEnsemble
from sbl_calc.features.builder import list_feature_columns
from sbl_calc.features.targets import list_target_columns
from sbl_calc.splits.walk_forward import load_walk_forward_splits


@dataclass
class ExperimentConfig:
    """Configuration for the Phase 2 Walk-Forward experiment grid."""

    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS
    horizons: tuple[int, ...] = HORIZONS
    base_models: tuple[str, ...] = tuple(sorted(BASE_MODELS))
    compression_methods: tuple[str, ...] = ("none", "pca", "pls")
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    # Calibration uses the last fraction of each fold's training tail (strictly before val).
    calibration_tail_frac: float = 0.2
    calibration_tail_min: int = 50


def _feature_subset(
    df: pd.DataFrame,
    lookback: int,
) -> list[str]:
    """Return the causal feature columns for a single lookback window (+ base cols)."""
    base = [
        "sbl_has_trade",
        "last_valid_vwap_rate",
        "last_valid_max_rate",
        "days_since_last_trade",
        "log_return_1d",
        "true_range_pct",
        "margin_to_vol_ratio",
    ]
    suffix = f"_{lookback}d"
    window_cols = [
        c
        for c in list_feature_columns((lookback,))
        if c not in base
    ]
    cols = [c for c in df.columns if c in set(base) | set(window_cols)]
    return cols


def _impute_and_stack(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute features using TRAIN medians only (no leakage), return arrays."""
    train_x = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    eval_x = eval_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    medians = train_x.median(numeric_only=True)
    train_x = train_x.fillna(medians).fillna(0.0)
    eval_x = eval_x.fillna(medians).fillna(0.0)
    return train_x.to_numpy(dtype=float), eval_x.to_numpy(dtype=float)


def _calibration_tail(
    train_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    """Return the trailing calibration slice of a fold's training frame."""
    n = len(train_df)
    tail = max(cfg.calibration_tail_min, int(round(n * cfg.calibration_tail_frac)))
    tail = min(tail, max(1, n - 1))
    return train_df.iloc[n - tail :]


def run_experiment(
    features_targets_path: Path,
    splits_path: Path,
    output_path: Path,
    cfg: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Run the full Phase 2 experiment grid and persist a JSON results bundle."""
    exp = cfg or ExperimentConfig()
    df = pd.read_parquet(features_targets_path)
    folds = load_walk_forward_splits(splits_path)

    target_cols = list_target_columns(exp.horizons)
    present_targets = [c for c in target_cols if c in df.columns]
    has_fill_cols = {h: f"target_has_fill_{h}" for h in exp.horizons}
    max_rate_cols = {h: f"target_max_rate_{h}" for h in exp.horizons}

    point_rows: list[dict[str, Any]] = []
    quantile_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []

    for fold in folds:
        train_df = df[(df["trade_date"] >= fold.train_start) & (df["trade_date"] <= fold.train_end)]
        val_df = df[(df["trade_date"] >= fold.val_start) & (df["trade_date"] <= fold.val_end)]
        if train_df.empty or val_df.empty:
            continue
        cal_df = _calibration_tail(train_df, exp)

        for lookback in exp.lookback_windows:
            feats = _feature_subset(df, lookback)
            if not feats:
                continue
            X_train, X_val = _impute_and_stack(train_df, val_df, feats)
            X_cal, _ = _impute_and_stack(train_df, cal_df, feats)

            for h in exp.horizons:
                tcol = max_rate_cols[h]
                fcol = has_fill_cols[h]
                if tcol not in df.columns or fcol not in df.columns:
                    continue
                # Only rows with an observed fill carry a finite rate target (D-05).
                tr_mask = (train_df[fcol].to_numpy() == 1.0) & np.isfinite(
                    train_df[tcol].to_numpy(dtype=float)
                )
                va_mask = (val_df[fcol].to_numpy() == 1.0) & np.isfinite(
                    val_df[tcol].to_numpy(dtype=float)
                )
                if tr_mask.sum() < 10 or va_mask.sum() < 5:
                    continue
                y_train = train_df[tcol].to_numpy(dtype=float)[tr_mask]
                y_val = val_df[tcol].to_numpy(dtype=float)[va_mask]
                Xt = X_train[tr_mask]
                Xv = X_val[va_mask]

                for base_model in exp.base_models:
                    for method in exp.compression_methods:
                        model = build_model(base_model=base_model, method=method)
                        model.fit(Xt, y_train)
                        pred = np.asarray(model.predict(Xv), dtype=float)
                        point_rows.append(
                            {
                                "fold_id": fold.fold_id,
                                "lookback": lookback,
                                "horizon": h,
                                "base_model": base_model,
                                "compression": method,
                                "n_train": int(tr_mask.sum()),
                                "n_val": int(va_mask.sum()),
                                "r2": r2_score(y_val, pred),
                                "mae": mae(y_val, pred),
                                "pinball_q50": multi_horizon_pinball_loss(
                                    y_val, pred, (0.5,)
                                )["pinball_q0.5"],
                            }
                        )

                # Baselines for model-validity comparison (EVAL-01).
                naive = naive_persistence_pinball(
                    val_df, tcol, fcol, (0.5,)
                )
                roll = rolling_historical_quantile_pinball(
                    train_df, val_df, tcol, fcol, quantile=0.5, window=60
                )
                shuf = target_shuffling_pinball(
                    train_df, val_df, tcol, fcol, (0.5,)
                )
                baseline_rows.append(
                    {
                        "fold_id": fold.fold_id,
                        "lookback": lookback,
                        "horizon": h,
                        "naive_persistence_pinball50": naive["pinball_mean"],
                        "rolling_hist_q50_pinball50": roll["pinball_mean"],
                        "target_shuffling_pinball50": shuf["pinball_mean"],
                    }
                )

            # Joint multi-horizon quantile model at this (fold, lookback).
            q_train_targets: dict[int, np.ndarray] = {}
            q_val_targets: dict[int, np.ndarray] = {}
            q_masks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for h in exp.horizons:
                tcol = max_rate_cols[h]
                fcol = has_fill_cols[h]
                if tcol not in df.columns or fcol not in df.columns:
                    continue
                tr_mask = (train_df[fcol].to_numpy() == 1.0) & np.isfinite(
                    train_df[tcol].to_numpy(dtype=float)
                )
                va_mask = (val_df[fcol].to_numpy() == 1.0) & np.isfinite(
                    val_df[tcol].to_numpy(dtype=float)
                )
                if tr_mask.sum() < 10 or va_mask.sum() < 5:
                    continue
                q_masks[h] = (tr_mask, va_mask)
                q_train_targets[h] = train_df[tcol].to_numpy(dtype=float)[tr_mask]
                q_val_targets[h] = val_df[tcol].to_numpy(dtype=float)[va_mask]

            if not q_masks:
                continue

            # Fit one quantile ensemble per horizon on its own filled training rows.
            base_q: dict[int, np.ndarray] = {}
            residuals_by_horizon: dict[int, np.ndarray] = {}
            point_by_horizon: dict[int, np.ndarray] = {}
            for h, (tr_mask, va_mask) in q_masks.items():
                ens = QuantileRegressorEnsemble(quantiles=exp.quantiles, alpha=1e-3)
                ens.fit(X_train[tr_mask], q_train_targets[h])
                point_by_horizon[h] = np.asarray(
                    ens.predict(X_val[va_mask])[:, len(exp.quantiles) // 2], dtype=float
                )
                base_q[h] = np.asarray(ens.predict(X_val[va_mask]), dtype=float)
                residuals_by_horizon[h] = q_train_targets[h] - np.asarray(
                    ens.predict(X_train[tr_mask])[:, len(exp.quantiles) // 2], dtype=float
                )

            for calib_mode in ("single", "joint", "none"):
                q_pred_by_h: dict[int, np.ndarray] = {}
                for h in q_masks:
                    if calib_mode == "single":
                        offsets = calibrate_single_horizon(
                            residuals_by_horizon, exp.quantiles
                        )[h]
                    elif calib_mode == "joint":
                        offsets = calibrate_joint_horizon(
                            residuals_by_horizon, exp.quantiles
                        )
                    else:
                        offsets = np.zeros(len(exp.quantiles), dtype=float)
                    q_pred_by_h[h] = apply_offsets(point_by_horizon[h], offsets)

                calib_eval = evaluate_calibration(
                    q_val_targets, q_pred_by_h, exp.quantiles
                )
                # Joint pinball across horizons (stack all rows/levels).
                stacked_true = np.concatenate(
                    [q_val_targets[h] for h in q_val_targets]
                )
                stacked_pred = np.concatenate(
                    [q_pred_by_h[h][:, len(exp.quantiles) // 2] for h in q_pred_by_h]
                )
                joint_pb = multi_horizon_pinball_loss(
                    stacked_true, stacked_pred, exp.quantiles
                )
                quantile_rows.append(
                    {
                        "fold_id": fold.fold_id,
                        "lookback": lookback,
                        "calibration": calib_mode,
                        "joint_pinball_mean": joint_pb["pinball_mean"],
                        "crossing_rate": calib_eval["pooled"]["crossing_rate"],
                        "mean_calibration_error": calib_eval["pooled"][
                            "mean_calibration_error"
                        ],
                        "per_horizon": calib_eval["per_horizon"],
                    }
                )

    point_df = pd.DataFrame(point_rows)
    quantile_df = pd.DataFrame(quantile_rows)
    baseline_df = pd.DataFrame(baseline_rows)

    results: dict[str, Any] = {
        "config": {
            "lookback_windows": list(exp.lookback_windows),
            "horizons": list(exp.horizons),
            "base_models": list(exp.base_models),
            "compression_methods": list(exp.compression_methods),
            "quantiles": list(exp.quantiles),
        },
        "folds": len(folds),
        "point_summary": _aggregate_point(point_df),
        "quantile_summary": _aggregate_quantile(quantile_df),
        "baseline_summary": _aggregate_baseline(baseline_df),
        "point_results": point_df.to_dict(orient="records"),
        "quantile_results": quantile_df.to_dict(orient="records"),
        "baseline_results": baseline_df.to_dict(orient="records"),
    }
    atomic_write_json(output_path, results)
    return results


def _aggregate_point(point_df: pd.DataFrame) -> dict[str, Any]:
    """Mean R^2 / MAE / pinball per (base_model, compression) and best cells."""
    if point_df.empty:
        return {}
    grouped = (
        point_df.groupby(["base_model", "compression"], sort=True)
        .agg(
            mean_r2=("r2", "mean"),
            mean_mae=("mae", "mean"),
            mean_pinball_q50=("pinball_q50", "mean"),
            n=("r2", "size"),
        )
        .reset_index()
    )
    # Per (lookback, horizon) best model by pinball.
    best_cells: list[dict[str, Any]] = []
    for (lb, h), grp in point_df.groupby(["lookback", "horizon"], sort=True):
        row = grp.loc[grp["pinball_q50"].idxmin()]
        best_cells.append(
            {
                "lookback": int(lb),
                "horizon": int(h),
                "best_model": row["base_model"],
                "best_compression": row["compression"],
                "pinball_q50": float(row["pinball_q50"]),
                "r2": float(row["r2"]),
            }
        )
    return {
        "by_model": grouped.to_dict(orient="records"),
        "best_per_cell": best_cells,
    }


def _aggregate_quantile(quantile_df: pd.DataFrame) -> dict[str, Any]:
    """Mean joint pinball / crossing / calibration error per calibration mode."""
    if quantile_df.empty:
        return {}
    grouped = (
        quantile_df.groupby("calibration", sort=True)
        .agg(
            mean_joint_pinball=("joint_pinball_mean", "mean"),
            mean_crossing_rate=("crossing_rate", "mean"),
            mean_calibration_error=("mean_calibration_error", "mean"),
            n=("joint_pinball_mean", "size"),
        )
        .reset_index()
    )
    return {"by_calibration": grouped.to_dict(orient="records")}


def _aggregate_baseline(baseline_df: pd.DataFrame) -> dict[str, Any]:
    """Mean baseline pinball per lookback/horizon and overall model-vs-baseline deltas."""
    if baseline_df.empty:
        return {}
    by_cell = (
        baseline_df.groupby(["lookback", "horizon"], sort=True)
        .agg(
            naive=("naive_persistence_pinball50", "mean"),
            rolling_hist=("rolling_hist_q50_pinball50", "mean"),
            target_shuffling=("target_shuffling_pinball50", "mean"),
            n=("naive_persistence_pinball50", "size"),
        )
        .reset_index()
    )
    overall = {
        "naive_persistence": float(baseline_df["naive_persistence_pinball50"].mean()),
        "rolling_hist_q50": float(baseline_df["rolling_hist_q50_pinball50"].mean()),
        "target_shuffling": float(baseline_df["target_shuffling_pinball50"].mean()),
    }
    return {"overall": overall, "by_cell": by_cell.to_dict(orient="records")}


__all__ = ["ExperimentConfig", "run_experiment"]