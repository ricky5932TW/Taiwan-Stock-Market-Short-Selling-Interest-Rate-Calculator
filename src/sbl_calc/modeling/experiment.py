"""Walk-Forward experiment runner for Phase 2 (MODL-01..04).

Consumes ``features_targets.parquet`` + ``walk_forward_splits.json`` produced by the
Phase 1 pipeline and runs, per fold and per (lookback, horizon) cell:

* point models: Linear / KNN / MLP, each with compression in {none, pca, pls}
  (MODL-01, MODL-02), scored by R^2, MAE and pinball loss at the median;
* a joint multi-horizon QuantileRegressor ensemble with single- vs joint-horizon
  out-of-sample residual calibration (MODL-03), scored by multi-quantile joint
  pinball loss, quantile crossing rate and mean calibration error.

The runner is deterministic and leakage-safe: every model and reducer is fit on the
fold's training rows only; validation rows are used solely for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.cache import atomic_write_json, atomic_write_parquet
from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS
from sbl_calc.features.builder import list_feature_columns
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
from sbl_calc.modeling.models import BASE_MODELS, QuantileRegressorEnsemble, build_model
from sbl_calc.splits.walk_forward import load_walk_forward_splits


@dataclass
class ExperimentConfig:
    """Configuration for the Phase 2 Walk-Forward experiment grid."""

    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS
    horizons: tuple[int, ...] = HORIZONS
    base_models: tuple[str, ...] = tuple(sorted(BASE_MODELS))
    compression_methods: tuple[str, ...] = ("none", "pca", "pls")
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    # Calibration uses a chronologically held-out tail of each fold's training set.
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
    window_cols = [
        c
        for c in list_feature_columns((lookback,))
        if c not in base
    ]
    allowed = set(base) | set(window_cols)
    return [c for c in df.columns if c in allowed]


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


def _split_fit_and_calibration(
    train_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split ``train_df`` into ``(fit_df, cal_df)`` with an embargo gap.

    Uses unique trading dates so all symbols on a given day stay together, and inserts
    a ``max(cfg.horizons)``-day embargo gap between ``fit_df`` and ``cal_df`` whenever
    enough trading days are available.
    """
    unique_dates = sorted(train_df["trade_date"].unique())
    n_dates = len(unique_dates)
    if n_dates < 5:
        return train_df, train_df.iloc[0:0]

    max_h = max(cfg.horizons) if cfg.horizons else 1
    if n_dates >= 60:
        cal_days = max(15, int(round(n_dates * cfg.calibration_tail_frac)))
        embargo = max_h if (n_dates - cal_days - max_h) >= max(20, int(n_dates * 0.4)) else 0
    else:
        cal_days = max(2, int(round(n_dates * cfg.calibration_tail_frac)))
        embargo = 0

    fit_end_idx = n_dates - cal_days - embargo
    if fit_end_idx <= 0:
        cal_days = max(1, n_dates // 5)
        fit_end_idx = n_dates - cal_days

    fit_dates = set(unique_dates[:fit_end_idx])
    cal_dates = set(unique_dates[n_dates - cal_days :])
    fit_df = train_df[train_df["trade_date"].isin(fit_dates)]
    cal_df = train_df[train_df["trade_date"].isin(cal_dates)]
    return fit_df, cal_df


def _quantile_col_prefix(q: float) -> str:
    return f"q{int(round(q * 100))}"


def run_experiment(
    features_targets_path: Path,
    splits_path: Path,
    output_path: Path,
    cfg: ExperimentConfig | None = None,
    oof_output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full Phase 2 experiment grid and persist JSON results + OOF predictions."""
    exp = cfg or ExperimentConfig()
    df = pd.read_parquet(features_targets_path)
    folds = load_walk_forward_splits(splits_path)

    has_fill_cols = {h: f"target_has_fill_{h}" for h in exp.horizons}
    max_rate_cols = {h: f"target_max_rate_{h}" for h in exp.horizons}
    mid_idx = len(exp.quantiles) // 2

    point_rows: list[dict[str, Any]] = []
    quantile_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []

    oof_point_store: dict[tuple[int, int, int, str, str], np.ndarray] = {}
    oof_meta_store: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    oof_quant_store: dict[tuple[int, int, int, str], np.ndarray] = {}

    for fold in folds:
        train_df = df[(df["trade_date"] >= fold.train_start) & (df["trade_date"] <= fold.train_end)]
        val_df = df[(df["trade_date"] >= fold.val_start) & (df["trade_date"] <= fold.val_end)]
        if train_df.empty or val_df.empty:
            continue
        fit_df, cal_df = _split_fit_and_calibration(train_df, exp)
        ref_pred_by_h: dict[int, np.ndarray] = {}

        for lookback in exp.lookback_windows:
            feats = _feature_subset(df, lookback)
            if not feats:
                continue
            X_train, X_val = _impute_and_stack(train_df, val_df, feats)
            if not fit_df.empty and not cal_df.empty:
                X_fit, X_cal = _impute_and_stack(fit_df, cal_df, feats)
            else:
                X_fit = np.empty((0, len(feats)), dtype=float)
                X_cal = np.empty((0, len(feats)), dtype=float)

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

                oof_meta_store[(fold.fold_id, lookback, h)] = (
                    val_df["trade_date"].to_numpy()[va_mask],
                    val_df["symbol"].to_numpy()[va_mask],
                    y_val,
                )

                for base_model in exp.base_models:
                    for method in exp.compression_methods:
                        model = build_model(base_model=base_model, method=method)
                        model.fit(Xt, y_train)
                        pred = np.asarray(model.predict(Xv), dtype=float)
                        oof_point_store[(fold.fold_id, lookback, h, base_model, method)] = pred
                        if h not in ref_pred_by_h and (
                            (base_model == "linear" and method == "none")
                            or ("linear" not in exp.base_models)
                        ):
                            ref_pred_by_h[h] = pred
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

            # Fit out-of-sample CQR per-quantile calibration residuals on fit_df -> cal_df,
            # preserving feature-dependent heteroscedastic slopes, then refit on full train_df.
            base_q: dict[int, np.ndarray] = {}
            residuals_by_horizon: dict[int, np.ndarray] = {}
            for h, (tr_mask, va_mask) in q_masks.items():
                tcol = max_rate_cols[h]
                fcol = has_fill_cols[h]

                ens = QuantileRegressorEnsemble(quantiles=exp.quantiles, alpha=1e-3)
                ens.fit(X_train[tr_mask], q_train_targets[h])
                val_q = np.asarray(ens.predict(X_val[va_mask]), dtype=float)
                base_q[h] = val_q

                used_oos_cal = False
                if not fit_df.empty and not cal_df.empty:
                    fit_mask = (fit_df[fcol].to_numpy() == 1.0) & np.isfinite(
                        fit_df[tcol].to_numpy(dtype=float)
                    )
                    cal_mask = (cal_df[fcol].to_numpy() == 1.0) & np.isfinite(
                        cal_df[tcol].to_numpy(dtype=float)
                    )
                    if fit_mask.sum() >= 10 and cal_mask.sum() >= 5:
                        ens_cal = QuantileRegressorEnsemble(quantiles=exp.quantiles, alpha=1e-3)
                        y_fit = fit_df[tcol].to_numpy(dtype=float)[fit_mask]
                        y_cal = cal_df[tcol].to_numpy(dtype=float)[cal_mask]
                        ens_cal.fit(X_fit[fit_mask], y_fit)
                        cal_q = np.asarray(ens_cal.predict(X_cal[cal_mask]), dtype=float)
                        residuals_by_horizon[h] = y_cal[:, None] - cal_q
                        used_oos_cal = True

                if not used_oos_cal:
                    tr_q = np.asarray(ens.predict(X_train[tr_mask]), dtype=float)
                    residuals_by_horizon[h] = q_train_targets[h][:, None] - tr_q

            single_offsets = calibrate_single_horizon(residuals_by_horizon, exp.quantiles)
            joint_offsets = calibrate_joint_horizon(residuals_by_horizon, exp.quantiles)
            sorted_h = sorted(q_val_targets)

            for calib_mode in ("single", "joint", "none"):
                q_pred_by_h: dict[int, np.ndarray] = {}
                for h in sorted_h:
                    if calib_mode == "single":
                        q_pred_by_h[h] = apply_offsets(base_q[h], single_offsets[h])
                    elif calib_mode == "joint":
                        q_pred_by_h[h] = apply_offsets(base_q[h], joint_offsets)
                    else:
                        # Monotone-rearranged 5-quantile ensemble predictions without residual re-calibration.
                        q_pred_by_h[h] = np.sort(base_q[h], axis=1)
                    oof_quant_store[(fold.fold_id, lookback, h, calib_mode)] = q_pred_by_h[h]

                calib_eval = evaluate_calibration(
                    q_val_targets, q_pred_by_h, exp.quantiles
                )
                # Multi-quantile joint pinball across ALL horizons and ALL quantile columns.
                stacked_true = np.concatenate([q_val_targets[h] for h in sorted_h])
                stacked_pred = np.concatenate([q_pred_by_h[h] for h in sorted_h], axis=0)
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

        # Baselines are lookback-invariant: compute once per (fold, horizon).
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
            naive = naive_persistence_pinball(
                val_df, tcol, fcol, (0.5,), train_df=train_df
            )
            roll = rolling_historical_quantile_pinball(
                train_df, val_df, tcol, fcol, quantile=0.5, window=60, horizon=h
            )
            shuf = target_shuffling_pinball(
                train_df, val_df, tcol, fcol, (0.5,), y_pred=ref_pred_by_h.get(h)
            )
            baseline_rows.append(
                {
                    "fold_id": fold.fold_id,
                    "horizon": h,
                    "naive_persistence_pinball50": naive["pinball_mean"],
                    "rolling_hist_q50_pinball50": roll["pinball_mean"],
                    "target_shuffling_pinball50": shuf["pinball_mean"],
                }
            )

    point_df = pd.DataFrame(point_rows)
    quantile_df = pd.DataFrame(quantile_rows)
    baseline_df = pd.DataFrame(baseline_rows)

    point_summary = _aggregate_point(point_df)
    quantile_summary = _aggregate_quantile(quantile_df)
    baseline_summary = _aggregate_baseline(baseline_df)

    # Determine best calibration mode (lowest mean_joint_pinball) for canonical OOF columns.
    best_calib_mode = "single"
    by_cal = quantile_summary.get("by_calibration", [])
    if by_cal:
        best_calib_mode = str(min(by_cal, key=lambda r: float(r["mean_joint_pinball"]))["calibration"])

    # Export OOF point & 5-quantile predictions for best model per (lookback, horizon) cell.
    best_cell_map: dict[tuple[int, int], tuple[str, str]] = {
        (int(c["lookback"]), int(c["horizon"])): (str(c["best_model"]), str(c["best_compression"]))
        for c in point_summary.get("best_per_cell", [])
    }
    oof_frames: list[pd.DataFrame] = []
    for (fid, lb, h), (dates_arr, syms_arr, y_true_arr) in sorted(oof_meta_store.items()):
        winner = best_cell_map.get((lb, h))
        if winner is None:
            continue
        b_model, b_comp = winner
        pt_pred = oof_point_store.get((fid, lb, h, b_model, b_comp))
        if pt_pred is None:
            continue
        frame_dict: dict[str, Any] = {
            "fold_id": np.full(len(y_true_arr), fid, dtype=int),
            "trade_date": dates_arr,
            "symbol": syms_arr,
            "lookback": np.full(len(y_true_arr), lb, dtype=int),
            "horizon": np.full(len(y_true_arr), h, dtype=int),
            "y_true": y_true_arr,
            "best_model": np.full(len(y_true_arr), b_model, dtype=object),
            "best_compression": np.full(len(y_true_arr), b_comp, dtype=object),
            "point_pred": pt_pred,
        }
        best_q_arr = oof_quant_store.get((fid, lb, h, best_calib_mode))
        for j, q in enumerate(exp.quantiles):
            qname = _quantile_col_prefix(q)
            if best_q_arr is not None and j < best_q_arr.shape[1]:
                frame_dict[qname] = best_q_arr[:, j]
            for cmode in ("none", "single", "joint"):
                q_arr = oof_quant_store.get((fid, lb, h, cmode))
                if q_arr is not None and j < q_arr.shape[1]:
                    frame_dict[f"{qname}_{cmode}"] = q_arr[:, j]
        oof_frames.append(pd.DataFrame(frame_dict))

    oof_path = oof_output_path or (output_path.parent / "phase2_oof_predictions.parquet")
    if oof_frames:
        oof_df = pd.concat(oof_frames, ignore_index=True)
    else:
        oof_df = pd.DataFrame(
            columns=[
                "fold_id",
                "trade_date",
                "symbol",
                "lookback",
                "horizon",
                "y_true",
                "best_model",
                "best_compression",
                "point_pred",
                *[_quantile_col_prefix(q) for q in exp.quantiles],
            ]
        )
    atomic_write_parquet(oof_path, oof_df)

    results: dict[str, Any] = {
        "config": {
            "lookback_windows": list(exp.lookback_windows),
            "horizons": list(exp.horizons),
            "base_models": list(exp.base_models),
            "compression_methods": list(exp.compression_methods),
            "quantiles": list(exp.quantiles),
        },
        "folds": len(folds),
        "best_calibration_mode": best_calib_mode,
        "oof_predictions_path": str(oof_path),
        "point_summary": point_summary,
        "quantile_summary": quantile_summary,
        "baseline_summary": baseline_summary,
        "point_results": point_df.to_dict(orient="records"),
        "quantile_results": quantile_df.to_dict(orient="records"),
        "baseline_results": baseline_df.to_dict(orient="records"),
    }
    atomic_write_json(output_path, results)
    return results


def _aggregate_point(point_df: pd.DataFrame) -> dict[str, Any]:
    """Mean R^2 / MAE / pinball per (base_model, compression) and fold-averaged best cells."""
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
    # Per (lookback, horizon) best model by fold-averaged pinball_q50.
    best_cells: list[dict[str, Any]] = []
    for (lb, h), grp in point_df.groupby(["lookback", "horizon"], sort=True):
        agg = (
            grp.groupby(["base_model", "compression"], as_index=False)
            .agg(
                pinball_q50=("pinball_q50", "mean"),
                r2=("r2", "mean"),
                mae=("mae", "mean"),
            )
        )
        row = agg.loc[agg["pinball_q50"].idxmin()]
        best_cells.append(
            {
                "lookback": int(lb),
                "horizon": int(h),
                "best_model": str(row["base_model"]),
                "best_compression": str(row["compression"]),
                "pinball_q50": float(row["pinball_q50"]),
                "r2": float(row["r2"]),
                "mae": float(row["mae"]),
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
    """Mean baseline pinball per horizon and overall model-vs-baseline summary."""
    if baseline_df.empty:
        return {}
    by_horizon = (
        baseline_df.groupby(["horizon"], sort=True)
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
    return {"overall": overall, "by_horizon": by_horizon.to_dict(orient="records")}


__all__ = ["ExperimentConfig", "run_experiment"]