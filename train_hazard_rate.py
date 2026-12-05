"""Train and export the Phase 3 GAME-01 hazard rate model on real Phase 1 data.

Trains per-horizon binary classifiers (target_has_fill_H) on the causal training
set (trade_date < last fold val_start) using Phase 1 feature columns with the
lending rate r prepended as the first feature. Applies monotonic projection and
exports models/hazard_rate_model.pkl.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from game.hazard_rate import _prepend_rate, save_hazard_rate_model
from sbl_calc.config import HORIZONS
from sbl_calc.features.builder import list_feature_columns
from sbl_calc.splits.walk_forward import load_walk_forward_splits


FEATURES_PATH = Path("data/processed/features_targets.parquet")
SPLITS_PATH = Path("data/processed/walk_forward_splits.json")
MODEL_PATH = Path("models/hazard_rate_model.pkl")
RANDOM_STATE = 20250101


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    feature_cols = list_feature_columns()
    print(f"Loaded {len(df)} rows, {len(feature_cols)} feature columns")

    folds = load_walk_forward_splits(SPLITS_PATH)
    last_val_start = folds[-1].val_start
    print(f"Last fold val_start: {last_val_start}")

    # Causal training set: trade_date < last fold val_start (maximal causal set).
    train_df = df[df["trade_date"] < last_val_start].copy()
    print(f"Causal training rows: {len(train_df)}")

    X = train_df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    # Impute missing values with train medians (training-serving parity).
    medians = pd.Series(np.nanmedian(X, axis=0), index=feature_cols)
    X = pd.DataFrame(X, columns=feature_cols).fillna(medians).to_numpy(dtype=float)

    # Build rate-conditioned training data per horizon.
    classifiers = {}
    for h in HORIZONS:
        has_fill_col = f"target_has_fill_{h}"
        max_rate_col = f"target_max_rate_{h}"
        has_fill = pd.to_numeric(train_df[has_fill_col], errors="coerce").to_numpy(dtype=float)
        max_rate = pd.to_numeric(train_df[max_rate_col], errors="coerce").to_numpy(dtype=float)
        # Rate offered: observed clearing rate when filled, else upper bound 20%.
        r = np.where(np.isfinite(max_rate), max_rate, 20.0)
        mask = np.isfinite(has_fill)
        print(
            f"H={h}: labeled={int(mask.sum())}/{len(has_fill)}, "
            f"fill_rate={float(has_fill[mask].mean()):.4f}"
        )

        # Prepend rate as first feature column.
        X_h = np.hstack([r.reshape(-1, 1), X])
        clf = LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        )
        clf.fit(X_h[mask], has_fill[mask])
        classifiers[str(h)] = clf
        print(f"H={h}: trained classifier on {int(mask.sum())} samples")

    n_features = X.shape[1] + 1  # rate + features
    bundle = {
        "schema_version": 1,
        "base_model": "logistic",
        "horizons": list(HORIZONS),
        "n_features": n_features,
        "feature_columns": ["rate"] + list_feature_columns(),
        "classifiers": classifiers,
        "random_state": RANDOM_STATE,
        "rate_prepended": True,
    }

    save_hazard_rate_model(bundle, MODEL_PATH)
    print(f"Exported hazard rate model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
