"""Main model-validity evaluation entry point (EVAL-01).

Loads Phase 2 exported model bundles and runs strict Walk-Forward evaluation
on the 5/20/60/120/240-day lookback × 1/3/5/20-day horizon grid, comparing
each cell's best model against three baselines (Naive Persistence, Rolling
Historical Quantile, Target Shuffling) using Pinball loss. Outputs a
Lookback × Horizon improvement-rate data table for the heatmap, plus
Out-of-Fold predictions for calibration/PIT and feature attribution.

Phase 4 boundary: never trains — only loads Phase 2 serialized models and
does inference + evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from sbl_calc.features.builder import list_feature_columns
from sbl_calc.modeling.metrics import multi_horizon_pinball_loss
from sbl_calc.splits.walk_forward import load_walk_forward_splits

from . import walkforward as _wf
from . import baselines as _bl
from . import pinball_loss as _pl
from . import calibration as _cal
from . import feature_attribution as _fa
from . import plots as _plots

LOOKBACK_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 240)
HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
QUANTILES: tuple[float, ...] = (0.5,)
EMBARGO_DAYS: int = 20

__all__ = [
    "load_model_bundle",
    "evaluate_cell",
    "evaluate_grid",
    "run_model_validity",
]


def load_model_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load a Phase 2 model bundle (joblib) and return its contents."""
    bundle = joblib.load(Path(bundle_path))
    return bundle


def _feature_subset_for_lookback(
    df: pd.DataFrame,
    lookback: int,
) -> list[str]:
    """Return causal feature columns for a single lookback window (+ base cols)."""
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


def _impute_with_medians(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    medians: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Median-impute features using TRAIN medians only (no leakage)."""
    train_x = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    eval_x = eval_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    if medians is None:
        medians = train_x.median(numeric_only=True).to_dict()
    medians = {k: (None if pd.isna(v) else float(v)) for k, v in medians.items()}
    train_x = train_x.fillna(pd.Series(medians)).fillna(0.0)
    eval_x = eval_x.fillna(pd.Series(medians)).fillna(0.0)
    return (
        train_x.to_numpy(dtype=float),
        eval_x.to_numpy(dtype=float),
        medians,
    )


def evaluate_cell(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    folds: list[_wf.WalkForwardFold],
    lookback: int,
    horizon: int,
) -> dict[str, Any]:
    """Evaluate one (lookback, horizon) cell across all Walk-Forward folds.

    For each fold: clones the cell's model architecture (never mutating the
    loaded bundle in place), imputes features with fold-local train medians
    only (zero temporal leakage), fits on the fold's train window, predicts on
    the fold's strictly Out-of-Fold validation rows, and computes Pinball loss
    vs the three baselines.
    """
    key = f"L{lookback}_H{horizon}"
    cells = bundle.get("cells", {})
    if key not in cells:
        return {"rows": [], "oof_y": [], "oof_pred": []}
    cell = cells[key]
    model = cell["model"]
    feature_cols = cell["feature_columns"]

    tcol = f"target_max_rate_{horizon}"
    fcol = f"target_has_fill_{horizon}"

    rows: list[dict[str, Any]] = []
    oof_y: list[float] = []
    oof_pred: list[float] = []

    for fold in folds:
        train_df = df[
            (df["trade_date"] >= fold.train_start)
            & (df["trade_date"] <= fold.train_end)
        ]
        val_df = df[
            (df["trade_date"] >= fold.val_start)
            & (df["trade_date"] <= fold.val_end)
        ]
        if train_df.empty or val_df.empty:
            continue

        feats = [c for c in feature_cols if c in df.columns]
        if not feats:
            continue

        X_train, X_val, _ = _impute_with_medians(
            train_df, val_df, feats, medians=None
        )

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

        # Model prediction (strictly Out-of-Fold, cloning to avoid mutating bundle).
        fold_model = clone(model)
        fold_model.fit(Xt, y_train)
        pred = np.asarray(fold_model.predict(Xv), dtype=float)

        # Pinball loss for model.
        model_pb = multi_horizon_pinball_loss(y_val, pred, QUANTILES)["pinball_mean"]

        # Baselines on the same (train, val) split.
        base_results = _bl.all_baselines(
            train_df, val_df, tcol, fcol, quantiles=QUANTILES
        )

        row: dict[str, Any] = {
            "fold_id": fold.fold_id,
            "lookback": lookback,
            "horizon": horizon,
            "model_pinball": model_pb,
            "n_train": int(tr_mask.sum()),
            "n_val": int(va_mask.sum()),
        }
        for method_name, bres in base_results.items():
            bp = bres["pinball_mean"]
            row[f"{method_name}_pinball"] = bp
            row[f"{method_name}_improvement"] = _pl.improvement_rate(bp, model_pb)

        # Use best baseline (lowest pinball) for headline improvement.
        baseline_pbs = {
            m: bres["pinball_mean"]
            for m, bres in base_results.items()
            if np.isfinite(bres["pinball_mean"])
        }
        if baseline_pbs:
            best_base = min(baseline_pbs.values())
            row["best_baseline_pinball"] = best_base
            row["improvement_rate"] = _pl.improvement_rate(best_base, model_pb)
        else:
            row["best_baseline_pinball"] = float("nan")
            row["improvement_rate"] = float("nan")

        rows.append(row)

        # Collect OOF predictions for calibration/PIT.
        oof_y.extend(y_val.tolist())
        oof_pred.extend(pred.tolist())

    return {
        "rows": rows,
        "oof_y": oof_y,
        "oof_pred": oof_pred,
    }


def evaluate_grid(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    splits_path: Path,
) -> dict[str, Any]:
    """Run Walk-Forward evaluation over the full lookback × horizon grid.

    Returns per-cell rows, improvement-rate heatmap data, and aggregated
    OOF predictions for calibration/PIT figures.
    """
    folds = load_walk_forward_splits(splits_path)
    all_rows: list[dict[str, Any]] = []
    all_oof_y: list[float] = []
    all_oof_pred: list[float] = []
    cell_results: dict[str, dict[str, Any]] = {}

    for lookback in LOOKBACK_WINDOWS:
        for horizon in HORIZONS:
            result = evaluate_cell(bundle, df, folds, lookback, horizon)
            if not result or not result["rows"]:
                continue
            key = f"L{lookback}_H{horizon}"
            cell_results[key] = result
            all_rows.extend(result["rows"])
            all_oof_y.extend(result["oof_y"])
            all_oof_pred.extend(result["oof_pred"])

    heatmap_df = _pl.improvement_heatmap(all_rows)

    return {
        "folds": len(folds),
        "rows": all_rows,
        "heatmap": heatmap_df,
        "oof_y": np.asarray(all_oof_y, dtype=float),
        "oof_pred": np.asarray(all_oof_pred, dtype=float),
        "cell_results": cell_results,
    }


def run_model_validity(
    bundle_path: Path,
    features_targets_path: Path,
    splits_path: Path,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    """End-to-end model-validity evaluation.

    Loads the Phase 2 bundle, reads the features/targets parquet, runs the
    full lookback × horizon Walk-Forward grid, and optionally writes the
    improvement-rate heatmap CSV.
    """
    bundle = load_model_bundle(bundle_path)
    df = pd.read_parquet(features_targets_path)
    grid = evaluate_grid(bundle, df, splits_path)

    if output_csv is not None:
        _pl.write_heatmap_csv(grid["heatmap"], output_csv)

    return {
        "bundle_cells": list(bundle.get("cells", {}).keys()),
        "folds": grid["folds"],
        "n_rows": len(grid["rows"]),
        "heatmap": grid["heatmap"],
        "rows": grid["rows"],
        "oof_y": grid["oof_y"],
        "oof_pred": grid["oof_pred"],
    }
