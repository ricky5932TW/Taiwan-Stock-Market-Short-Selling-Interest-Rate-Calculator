"""跨週期風險函數模型 (Hazard Rate) — GAME-01.

P(fill | r, H) = 1 - prod_{h=1}^{H} (1 - lambda(h | r))

其中 lambda(h | r) 為第 h 天條件成交危險率。對任一掛單利率 r，在
H ∈ {1, 3, 5, 20} 上嚴格滿足跨週期單約束：P(fill | r, H1) <= P(fill | r, H2)
當 H1 < H2。

串接 Phase 2 特徵管線進行特徵標準化，以 Phase 1 target_has_fill_H 作為
二元目標。模型成品序列化為 models/hazard_rate_model.pkl，供 Phase 4
跨週期推導與 Phase 5 即時推論載入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS
from sbl_calc.features.builder import list_feature_columns
from game.monotonic_projection import (
    enforce_monotonicity,
    MonotonicProjectionResult,
    isotonic_project,
)


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
RANDOM_STATE = 20250101


@dataclass(slots=True)
class HazardRateModel:
    """Serialized hazard-rate model bundle.

    Fields
    ------
    hazard_rates : dict[int, float] | None
        lambda(h | r) per horizon for the last queried r (H in keys).
    fill_probabilities : dict[int, float] | None
        P(fill | r, H) per horizon for the last queried r.
    monotonicity_violations : list[tuple[int, float, float]]
        (H_index, original, fixed) violations recorded after projection.
    """

    hazard_rates: dict[int, float] | None = None
    fill_probabilities: dict[int, float] | None = None
    monotonicity_violations: list[tuple[int, float, float]] = field(
        default_factory=list
    )


def _target_col(horizon: int) -> str:
    return f"target_has_fill_{horizon}"


def _prepend_rate(r: float, X: np.ndarray) -> np.ndarray:
    """Prepend the lending rate r as the first feature column."""
    rate_col = np.full((X.shape[0], 1), float(r), dtype=float)
    return np.hstack([rate_col, X])


def compute_hazard_rates(
    r: float,
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any] | None = None,
) -> dict[int, float]:
    """Compute conditional hazard rates lambda(h | r) for h in horizons.

    The lending rate r is prepended to the feature vector so the trained
    classifier (fit on (r, features) -> target_has_fill_H) receives a
    rate-conditioned input.

    lambda(H | r) = 1 - (1 - P(fill | r, H))^(1/H).
    """
    if model_bundle is None:
        raise ValueError("model_bundle must be provided (trained per-horizon classifiers)")

    X = _as_feature_array(features)
    X = _prepend_rate(r, X)
    hazard_rates: dict[int, float] = {}
    for h in horizons:
        key = str(h)
        clf = model_bundle["classifiers"].get(key)
        if clf is None:
            raise KeyError(f"No trained classifier for horizon H={h}")
        p_fill = float(np.clip(clf.predict_proba(X)[:, 1][0], 0.0, 1.0))
        # lambda(h | r) = 1 - (1 - P(fill | r, h))^(1/h)
        lam = 1.0 - (1.0 - p_fill) ** (1.0 / h)
        hazard_rates[h] = float(np.clip(lam, 0.0, 1.0))
    return hazard_rates


def compute_fill_probability(
    r: float,
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any] | None = None,
    enforce_monotone: bool = True,
) -> dict[int, float]:
    """Compute P(fill | r, H) = 1 - prod_{h=1}^{H} (1 - lambda(h | r)).

    Returns dict mapping horizon -> fill probability. When enforce_monotone=True,
    applies monotonic projection so probabilities are non-decreasing in H.
    """
    if model_bundle is None:
        raise ValueError("model_bundle must be provided")

    hazard_rates = compute_hazard_rates(
        r, features, horizons=horizons, model_bundle=model_bundle
    )

    fill_probs: dict[int, float] = {}
    survival = 1.0
    for h in sorted(horizons):
        lam = hazard_rates[h]
        survival *= 1.0 - lam
        fill_probs[h] = float(np.clip(1.0 - survival, 0.0, 1.0))

    if enforce_monotone:
        h_vals = sorted(horizons)
        probs_arr = np.array([fill_probs[h] for h in h_vals], dtype=float)
        result = enforce_monotonicity(probs_arr, h_vals, mode="projection")
        for h, fx in zip(h_vals, result.fixed_probs):
            fill_probs[h] = float(fx)

    return fill_probs


def _as_feature_array(
    features: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    if isinstance(features, pd.DataFrame):
        return features.to_numpy(dtype=float)
    return np.asarray(features, dtype=float)


def train_hazard_rate_model(
    X: np.ndarray | pd.DataFrame,
    y_dict: dict[int, np.ndarray],
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    base_model: str = "logistic",
    rates: np.ndarray | None = None,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Train per-horizon binary classifiers for hazard-rate decomposition.

    For each horizon H, fits a classifier on (r, features) -> target_has_fill_H.
    The lending rate r is prepended as the first feature column so the trained
    classifier can produce rate-conditioned fill probabilities P(fill | r, H).
    Returns a model_bundle dict with per-horizon classifiers and feature metadata.
    """
    X_arr = _as_feature_array(X)
    if rates is not None:
        rates_arr = np.asarray(rates, dtype=float).ravel()
        if rates_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"rates length {rates_arr.shape[0]} != X rows {X_arr.shape[0]}"
            )
        X_arr = np.hstack([rates_arr.reshape(-1, 1), X_arr])
    n_features = X_arr.shape[1]

    classifiers: dict[str, Any] = {}
    for h in horizons:
        key = str(h)
        y = np.asarray(y_dict[h], dtype=float).ravel()
        mask = np.isfinite(y)
        if mask.sum() < 10:
            # Not enough labeled samples; fall back to a constant prior.
            prior = float(np.nanmean(y[mask])) if mask.any() else 0.5
            classifiers[key] = _ConstantClassifier(prior=prior)
            continue

        if base_model == "logistic":
            clf = LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )
        elif base_model == "gradient_boosting":
            clf = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=RANDOM_STATE,
            )
        else:
            raise ValueError(
                f"Unknown base_model: {base_model!r}; expected 'logistic' or 'gradient_boosting'"
            )

        clf.fit(X_arr[mask], y[mask])
        classifiers[key] = clf

    if feature_columns is None:
        feature_columns = list_feature_columns(LOOKBACK_WINDOWS)
    bundle: dict[str, Any] = {
        "schema_version": 1,
        "base_model": base_model,
        "horizons": list(horizons),
        "n_features": n_features,
        "feature_columns": feature_columns,
        "classifiers": classifiers,
        "random_state": RANDOM_STATE,
        "rate_prepended": True,
    }
    return bundle


def save_hazard_rate_model(
    model_bundle: dict[str, Any],
    path: Path | str = Path("models/hazard_rate_model.pkl"),
) -> Path:
    """Serialize the hazard-rate model bundle to disk via joblib."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, target)
    return target


def load_hazard_rate_model(
    path: Path | str = Path("models/hazard_rate_model.pkl"),
) -> dict[str, Any]:
    """Load a serialized hazard-rate model bundle from disk."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Hazard rate model not found: {target}")
    return joblib.load(target)


class _ConstantClassifier:
    """Fallback classifier returning a constant prior probability."""

    def __init__(self, prior: float = 0.5) -> None:
        self.prior = float(np.clip(prior, 0.0, 1.0))
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        n = X_arr.shape[0]
        return np.column_stack(
            [np.full(n, 1.0 - self.prior), np.full(n, self.prior)]
        )


__all__ = [
    "DEFAULT_HORIZONS",
    "HazardRateModel",
    "compute_hazard_rates",
    "compute_fill_probability",
    "train_hazard_rate_model",
    "save_hazard_rate_model",
    "load_hazard_rate_model",
    "enforce_monotonicity",
    "isotonic_project",
    "MonotonicProjectionResult",
]
