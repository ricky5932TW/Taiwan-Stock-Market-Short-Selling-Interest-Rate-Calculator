"""Model export & standalone inference for Phase 2 (MODL-04).

Trains a single best-on-validation model per (lookback, horizon) cell from the
experiment results, packages the fitted estimator together with the preprocessing
recipe (feature columns + train medians) into one joblib bundle, and exposes a pure
``load_and_predict`` path that Phase 5 reuses without any training code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sbl_calc.cache import atomic_write_json
from sbl_calc.features.builder import list_feature_columns
from sbl_calc.modeling.experiment import ExperimentConfig, _feature_subset, _impute_and_stack
from sbl_calc.modeling.models import build_model


def train_and_export(
    features_targets_path: Path,
    splits_path: Path,
    results_path: Path,
    model_bundle_path: Path,
    cfg: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Train the best model per (lookback, horizon) cell and export a loadable bundle.

    The "best" model per cell is read from the experiment results ``point_summary``
    best-per-cell table. Each cell model is fit on the union of all fold-training rows
    up to the last fold's validation start (maximal causal training set), with train
    medians stored for serving-time imputation.
    """
    exp = cfg or ExperimentConfig()
    df = pd.read_parquet(features_targets_path)
    with open(results_path, encoding="utf-8") as fh:
        results = json.load(fh)
    best_cells = results.get("point_summary", {}).get("best_per_cell", [])
    if not best_cells:
        raise ValueError("No best-per-cell entries in experiment results; run experiment first")

    from sbl_calc.splits.walk_forward import load_walk_forward_splits

    folds = load_walk_forward_splits(splits_path)
    # Strict causal active-SBL boundary: folds[0].train_start through folds[-1].train_end (respecting embargo).
    train_start = folds[0].train_start if folds else str(df["trade_date"].min())
    train_end = folds[-1].train_end if folds else str(df["trade_date"].max())
    train_df = df[(df["trade_date"] >= train_start) & (df["trade_date"] <= train_end)]

    # Select best lookback per horizon (lowest fold-averaged pinball_q50).
    by_horizon: dict[int, list[dict[str, Any]]] = {}
    for cell in best_cells:
        by_horizon.setdefault(int(cell["horizon"]), []).append(cell)
    best_lookback_per_horizon: dict[str, int] = {
        str(h): int(min(cells_h, key=lambda c: float(c["pinball_q50"]))["lookback"])
        for h, cells_h in sorted(by_horizon.items())
    }

    bundle: dict[str, Any] = {
        "schema_version": 1,
        "lookback_windows": list(exp.lookback_windows),
        "horizons": list(exp.horizons),
        "quantiles": list(exp.quantiles),
        "train_start": str(train_start),
        "train_end": str(train_end),
        "best_lookback_per_horizon": best_lookback_per_horizon,
        "cells": {},
    }

    max_rate_cols = {h: f"target_max_rate_{h}" for h in exp.horizons}
    has_fill_cols = {h: f"target_has_fill_{h}" for h in exp.horizons}

    for cell in best_cells:
        lb = int(cell["lookback"])
        h = int(cell["horizon"])
        feats = _feature_subset(df, lb)
        if not feats:
            continue
        tcol = max_rate_cols[h]
        fcol = has_fill_cols[h]
        mask = (train_df[fcol].to_numpy() == 1.0) & np.isfinite(
            train_df[tcol].to_numpy(dtype=float)
        )
        if mask.sum() < 10:
            continue
        X_train, _ = _impute_and_stack(train_df, train_df, feats)
        medians = train_df[feats].apply(pd.to_numeric, errors="coerce").median(numeric_only=True)
        y_train = train_df[tcol].to_numpy(dtype=float)[mask]
        model = build_model(
            base_model=str(cell["best_model"]),
            method=str(cell["best_compression"]),
        )
        model.fit(X_train[mask], y_train)
        key = f"L{lb}_H{h}"
        bundle["cells"][key] = {
            "lookback": lb,
            "horizon": h,
            "base_model": str(cell["best_model"]),
            "compression": str(cell["best_compression"]),
            "feature_columns": feats,
            "medians": {k: (None if pd.isna(v) else float(v)) for k, v in medians.items()},
            "model": model,
        }

    joblib.dump(bundle, model_bundle_path)
    manifest = {
        "schema_version": 1,
        "model_bundle": str(model_bundle_path),
        "cells": sorted(bundle["cells"].keys()),
        "train_start": str(train_start),
        "train_end": str(train_end),
        "best_lookback_per_horizon": best_lookback_per_horizon,
    }
    atomic_write_json(model_bundle_path.with_suffix(".manifest.json"), manifest)
    return manifest


def load_and_predict(
    model_bundle_path: Path,
    symbol_df: pd.DataFrame,
    lookback: int,
    horizon: int,
) -> np.ndarray:
    """Standalone inference: load the bundle and predict one (lookback, horizon) cell.

    ``symbol_df`` is a single-symbol causal feature frame (as produced by
    ``build_symbol_features``). No training happens here (MODL-04 serving parity).
    """
    bundle = joblib.load(model_bundle_path)
    key = f"L{lookback}_H{horizon}"
    if key not in bundle["cells"]:
        raise KeyError(f"Cell {key} not present in model bundle")
    cell = bundle["cells"][key]
    feats: list[str] = cell["feature_columns"]
    medians = cell["medians"]
    x = symbol_df[feats].apply(pd.to_numeric, errors="coerce").copy()
    for col in feats:
        med = medians.get(col)
        x[col] = x[col].fillna(0.0 if med is None else med).fillna(0.0)
    model = cell["model"]
    x_arr = x.to_numpy(dtype=float)
    # CompressedRegressor already applies self.scaler_.transform() inside predict().
    # Only apply an external scaler if a legacy raw estimator without scaler_ is loaded.
    scaler = cell.get("scaler")
    if scaler is not None and not hasattr(model, "scaler_"):
        x_arr = scaler.transform(x_arr)
    return np.asarray(model.predict(x_arr), dtype=float)


__all__ = ["train_and_export", "load_and_predict"]