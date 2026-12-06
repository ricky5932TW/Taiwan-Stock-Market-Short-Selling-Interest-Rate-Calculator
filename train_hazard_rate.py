"""Train and export the Phase 3 GAME-01 hazard rate model on real Phase 1 data.

Trains per-horizon fill-probability classifiers via rate-grid expansion on the
strictly causal active-SBL training set
(folds[0].train_start <= trade_date <= folds[-1].train_end, excluding pre-SBL
warmup rows and respecting the 20-day embargo before the final validation fold)
using `train_hazard_rate_model` from `src/game/hazard_rate.py`.
Exports `models/hazard_rate_model.pkl`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import (
    DEFAULT_RATE_GRID,
    save_hazard_rate_model,
    train_hazard_rate_model,
)
from sbl_calc.config import HORIZONS
from sbl_calc.features.builder import list_feature_columns
from sbl_calc.splits.walk_forward import load_walk_forward_splits


FEATURES_PATH = Path("data/processed/features_targets.parquet")
SPLITS_PATH = Path("data/processed/walk_forward_splits.json")
MODEL_PATH = Path("models/hazard_rate_model.pkl")


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    feature_cols = list_feature_columns()
    print(f"Loaded {len(df)} rows, {len(feature_cols)} feature columns")

    folds = load_walk_forward_splits(SPLITS_PATH)
    train_start = folds[0].train_start
    train_end = folds[-1].train_end
    print(
        f"Causal training window: {train_start} .. {train_end} "
        f"(embargo={folds[-1].embargo_days}d, val_start={folds[-1].val_start})"
    )

    # Strictly causal active-SBL training set (excluding pre-SBL warmup rows & respecting embargo).
    train_df = df[
        (df["trade_date"] >= train_start) & (df["trade_date"] <= train_end)
    ].copy()
    print(
        f"Causal training rows ({train_start} <= trade_date <= {train_end}): {len(train_df)}"
    )

    X = (
        train_df[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    y_dict: dict[int, np.ndarray] = {}
    max_rates_dict: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        has_fill = pd.to_numeric(
            train_df[f"target_has_fill_{h}"], errors="coerce"
        ).to_numpy(dtype=float)
        max_rate = pd.to_numeric(
            train_df[f"target_max_rate_{h}"], errors="coerce"
        ).to_numpy(dtype=float)
        y_dict[h] = has_fill
        max_rates_dict[h] = max_rate
        mask = np.isfinite(has_fill)
        print(
            f"H={h}: labeled={int(mask.sum())}/{len(has_fill)}, "
            f"fill_rate={float(has_fill[mask].mean()):.4f}"
        )

    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
        rate_grid=DEFAULT_RATE_GRID,
        feature_columns=feature_cols,
        train_end=train_end,
    )

    # Verify rate coefficient is strictly negative for all horizons.
    print("\nStandardized rate coefficients:")
    for h in HORIZONS:
        coef = bundle["rate_coefs"].get(str(h))
        print(f"  H={h}: rate_coef={coef:.6f}")
        if coef is None or coef >= 0.0:
            raise RuntimeError(
                f"Expected strictly negative rate_coef for H={h}, got {coef}"
            )

    save_hazard_rate_model(bundle, MODEL_PATH)
    print(f"\nExported hazard rate model to {MODEL_PATH}")

    # Sanity check: sample P(fill | r, H) on training median features.
    pipeline = FillProbabilityPipeline(model_bundle=bundle)
    sample_rates = [0.5, 2.0, 5.0, 10.0, 16.0]
    grid_probs = pipeline.scan_rates(sample_rates, features=None)
    print("\nSample P(fill | r, H) on training median features:")
    header = "  rate%  | " + " | ".join(f"H={h:>2d}  " for h in HORIZONS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r_val, row in zip(sample_rates, grid_probs):
        vals = " | ".join(f"{p:6.4f}" for p in row)
        print(f"  {r_val:5.1f}% | {vals}")


if __name__ == "__main__":
    main()
