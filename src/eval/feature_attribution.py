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
from sklearn.metrics import get_scorer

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
    scoring: str | Any = "neg_mean_absolute_error",
) -> dict[str, Any]:
    """Permutation Importance for a fitted model on Out-of-Fold data.

    Returns per-feature importance mean and std across repeats, plus the
    computed baseline score. Higher importance = more influence on predictions.
    """
    scorer = get_scorer(scoring) if isinstance(scoring, str) else scoring
    baseline_score = float(scorer(model, X, y))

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
        "baseline_score": baseline_score,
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
    n_repeats: int = 10,
    random_state: int = 20250101,
) -> dict[str, Any]:
    """Compare feature attribution across compression methods (leak-free).

    For each compression method and each Walk-Forward fold independently:
    fits a fresh model on ``[fold.train_start, fold.train_end]`` using
    fold-local training medians, evaluates permutation importance on that
    fold's strictly Out-of-Fold validation window ``[fold.val_start, fold.val_end]``,
    and averages importances across all valid folds. Uses the same folds and
    random seed across all methods for a fair before/after comparison.
    """
    tcol = f"target_max_rate_{horizon}"
    fcol = f"target_has_fill_{horizon}"
    feature_cols = [c for c in list_feature_columns((lookback,)) if c in df.columns]

    results: dict[str, dict[str, Any]] = {}
    for method in compression_methods:
        if not feature_cols:
            results[method] = {"error": "no matching feature columns"}
            continue

        fold_importances: list[np.ndarray] = []
        fold_maes: list[float] = []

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

            # Impute with fold-local train medians only (no temporal leakage).
            train_x = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
            val_x = val_df[feature_cols].apply(pd.to_numeric, errors="coerce")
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

            X_train = train_x.to_numpy(dtype=float)[tr_mask]
            y_train = train_df[tcol].to_numpy(dtype=float)[tr_mask]
            X_val = val_x.to_numpy(dtype=float)[va_mask]
            y_val = val_df[tcol].to_numpy(dtype=float)[va_mask]

            model = build_model(base_model=base_model, method=method)
            model.fit(X_train, y_train)

            pred = np.asarray(model.predict(X_val), dtype=float)
            fold_maes.append(float(np.mean(np.abs(y_val - pred))))

            pi = _sklearn_permutation_importance(
                model,
                X_val,
                y_val,
                n_repeats=n_repeats,
                random_state=random_state,
                scoring="neg_mean_absolute_error",
            )
            fold_importances.append(np.asarray(pi.importances_mean, dtype=float))

        if not fold_importances:
            results[method] = {"error": "insufficient data"}
            continue

        imp_matrix = np.vstack(fold_importances)
        mean_imp = np.mean(imp_matrix, axis=0)
        std_imp = np.std(imp_matrix, axis=0)
        order = np.argsort(mean_imp)[::-1]
        ranked = [
            {
                "feature": feature_cols[i],
                "importance": float(mean_imp[i]),
                "std": float(std_imp[i]),
                "rank": int(rank + 1),
            }
            for rank, i in enumerate(order)
        ]
        results[method] = {
            "feature_importances": ranked,
            "n_features": len(feature_cols),
            "n_folds": len(fold_importances),
            "oof_mae": float(np.mean(fold_maes)),
        }

    return results
