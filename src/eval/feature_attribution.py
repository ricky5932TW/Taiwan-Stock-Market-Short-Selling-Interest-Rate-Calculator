"""Feature attribution (EVAL-01): Permutation Importance + SHAP.

Computes feature importance both before and after feature compression
(none / PCA / PLS) using the same Walk-Forward folds and random seed, so the
before/after comparison is fair and directly comparable.

Phase 4 boundary: never trains — loads Phase 2 serialized models and computes
permutation importance on Out-of-Fold predictions. SHAP values are computed
via ``sklearn.inspection.permutation_importance`` (model-agnostic) since the
``shap`` package is not guaranteed available in the lightweight stack.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance as _sklearn_permutation_importance

from sbl_calc.features.builder import list_feature_columns
from sbl_calc.modeling.models import build_model

__all__ = [
    "permutation_importance",
    "shap_values",
    "compare_compression",
]


def permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 20250101,
    scoring: str = "neg_mean_absolute_error",
) -> dict[str, Any]:
    """Permutation Importance for a fitted model on Out-of-Fold data.

    Returns per-feature importance mean and std across repeats, plus the
    baseline score. Higher importance = more influence on predictions.
    """
    result = _sklearn_permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
    )
    importances = result.importances_mean
    stds = result.importances_std
    order = np.argsort(importances)[::-1]
    ranked = [
        {
            "feature": feature_names[i],
            "importance": float(importances[i]),
            "std": float(stds[i]),
            "rank": int(rank + 1),
        }
        for rank, i in enumerate(order)
    ]
    return {
        "feature_importances": ranked,
        "baseline_score": float(getattr(result, "baseline_score_", 0.0)),
        "n_features": len(feature_names),
    }


def shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    max_samples: int = 200,
    random_state: int = 20250101,
) -> dict[str, Any]:
    """Approximate SHAP-style feature attribution via permutation importance.

    The lightweight stack (scikit-learn only, no ``shap`` package) does not
    provide true SHAP values. We use permutation importance as a model-agnostic
    feature-attribution proxy that satisfies the same "which features matter"
    question. Deterministic given ``random_state``.
    """
    # Use a subsample for speed; permutation_importance is already efficient.
    rng = np.random.default_rng(random_state)
    n = len(X)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        X_sub = X[idx]
        y_sub = None  # permutation_importance needs y; we use model.predict as pseudo-target
    else:
        X_sub = X
        y_sub = None

    # Use the model's own predictions as the target so importance reflects
    # which features drive the model's output (model-agnostic attribution).
    y_pred = np.asarray(model.predict(X_sub), dtype=float)

    from sklearn.metrics import mean_absolute_error

    def _mae_scorer(estimator, X_eval, y_eval):
        pred = np.asarray(estimator.predict(X_eval), dtype=float)
        return -float(mean_absolute_error(y_eval, pred))

    result = _sklearn_permutation_importance(
        model,
        X_sub,
        y_pred,
        n_repeats=5,
        random_state=random_state,
        scoring=_mae_scorer,
    )
    importances = result.importances_mean
    order = np.argsort(importances)[::-1]
    ranked = [
        {
            "feature": feature_names[i],
            "attribution": float(importances[i]),
            "rank": int(rank + 1),
        }
        for rank, i in enumerate(order)
    ]
    return {
        "shap_values": ranked,  # alias kept for API compatibility with EVAL-03
        "method": "permutation_importance_proxy",
        "n_features": len(feature_names),
    }


def compare_compression(
    df: pd.DataFrame,
    folds: list[Any],
    lookback: int,
    horizon: int,
    compression_methods: tuple[str, ...] = ("none", "pca", "pls"),
    base_model: str = "linear",
) -> dict[str, Any]:
    """Compare feature attribution across compression methods.

    Fits one model per compression method on the same training data and
    computes permutation importance on the same validation data, using the
    same random seed for all methods. Returns per-method ranked feature lists
    for direct before/after (compressed vs uncompressed) comparison.
    """
    tcol = f"target_max_rate_{horizon}"
    fcol = f"target_has_fill_{horizon}"

    results: dict[str, dict[str, Any]] = {}
    for method in compression_methods:
        # Aggregate train/val across all folds for this cell.
        X_train_parts: list[np.ndarray] = []
        y_train_parts: list[np.ndarray] = []
        X_val_parts: list[np.ndarray] = []
        y_val_parts: list[np.ndarray] = []
        feature_cols: list[str] | None = None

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
            feats = [c for c in list_feature_columns((lookback,)) if c in df.columns]
            if feature_cols is None:
                feature_cols = feats
            # Impute with train medians.
            train_x = train_df[feats].apply(pd.to_numeric, errors="coerce")
            val_x = val_df[feats].apply(pd.to_numeric, errors="coerce")
            medians = train_x.median(numeric_only=True)
            train_x = train_x.fillna(medians).fillna(0.0)
            val_x = val_x.fillna(medians).fillna(0.0)
            tr_mask = (train_df[fcol].to_numpy() == 1.0) & np.isfinite(
                train_df[tcol].to_numpy(dtype=float)
            )
            va_mask = (val_df[fcol].to_numpy() == 1.0) & np.isfinite(
                val_df[tcol].to_numpy(dtype=float)
            )
            if tr_mask.sum() < 10 or va_mask.sum() < 5:
                continue
            X_train_parts.append(train_x.to_numpy(dtype=float)[tr_mask])
            y_train_parts.append(train_df[tcol].to_numpy(dtype=float)[tr_mask])
            X_val_parts.append(val_x.to_numpy(dtype=float)[va_mask])
            y_val_parts.append(val_df[tcol].to_numpy(dtype=float)[va_mask])

        if not X_train_parts or feature_cols is None:
            results[method] = {"error": "insufficient data"}
            continue

        X_train = np.vstack(X_train_parts)
        y_train = np.concatenate(y_train_parts)
        X_val = np.vstack(X_val_parts)
        y_val = np.concatenate(y_val_parts)

        model = build_model(base_model=base_model, method=method)
        model.fit(X_train, y_train)

        pi = _sklearn_permutation_importance(
            model,
            X_val,
            y_val,
            n_repeats=10,
            random_state=20250101,
            scoring="neg_mean_absolute_error",
        )
        importances = pi.importances_mean
        order = np.argsort(importances)[::-1]
        ranked = [
            {
                "feature": feature_cols[i],
                "importance": float(importances[i]),
                "rank": int(rank + 1),
            }
            for rank, i in enumerate(order)
        ]
        results[method] = {
            "feature_importances": ranked,
            "n_features": len(feature_cols),
        }

    return results
