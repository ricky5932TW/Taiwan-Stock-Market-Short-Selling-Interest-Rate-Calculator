"""跨週期成交機率與風險函數模型 (Hazard Rate / Fill Probability) — GAME-01.

直接針對各等待窗口 H ∈ {1, 3, 5, 20} 估計累積成交機率：
    P_raw(fill | r, H, X) = P(target_has_fill_H = 1 且 target_max_rate_H >= r | X)

訓練時透過代表性掛單利率網格（rate-grid expansion）展開樣本 (i, r) 並建立
二元標籤 y(i, r) = 1{has_fill_H[i] == 1 and max_rate_H[i] >= r}，徹底消除
以 r=20.0 填補未成交樣本所造成的目標洩漏。

每個 H 的分類器皆以 sklearn Pipeline 封裝：
    SimpleImputer(strategy="median") -> StandardScaler() -> LogisticRegression(max_iter=500, C=1.0)
確保訓練與推論特徵標準化完全一致，並於推論階段以 Isotonic Regression 強制：
  1. 跨週期單調非遞減：P(fill | r, H=1) <= P(fill | r, H=3) <= P(fill | r, H=5) <= P(fill | r, H=20)
  2. 利率網格單調非遞增：r1 < r2 => P(fill | r1, H) >= P(fill | r2, H)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sbl_calc.config import LOOKBACK_WINDOWS
from sbl_calc.features.builder import list_feature_columns
from game.monotonic_projection import (
    MonotonicProjectionResult,
    enforce_monotone_decreasing,
    enforce_monotonicity,
    isotonic_project,
)


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
DEFAULT_RATE_GRID: tuple[float, ...] = (
    0.1,
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    16.0,
)
RANDOM_STATE = 20250101


@dataclass(slots=True)
class HazardRateModel:
    """Serialized hazard-rate model snapshot.

    Fields
    ------
    hazard_rates : dict[int, float] | None
        Discrete interval hazard lambda_k = P(fill in (H_{k-1}, H_k] | no fill by H_{k-1}, r).
    fill_probabilities : dict[int, float] | None
        Cumulative P(fill | r, H) per horizon for the last queried r.
    monotonicity_violations : list[tuple[int, float, float]]
        (H_index, original, fixed) violations recorded after isotonic projection.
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


def _as_feature_array(
    features: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    if isinstance(features, pd.DataFrame):
        arr = features.to_numpy(dtype=float)
    else:
        arr = np.asarray(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _predict_raw_fill_probabilities(
    r: float,
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any],
) -> dict[int, float]:
    """Predict raw cumulative P_raw(fill | r, H, X) directly per horizon."""
    X = _as_feature_array(features)
    X_with_r = _prepend_rate(r, X)
    raw_probs: dict[int, float] = {}
    for h in sorted(horizons):
        key = str(h)
        clf = model_bundle["classifiers"].get(key)
        if clf is None:
            raise KeyError(f"No trained classifier for horizon H={h}")
        p_fill = float(np.clip(clf.predict_proba(X_with_r)[:, 1][0], 0.0, 1.0))
        raw_probs[int(h)] = p_fill
    return raw_probs


def compute_fill_probability(
    r: float,
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any] | None = None,
    enforce_monotone: bool = True,
    return_violations: bool = False,
) -> dict[int, float] | tuple[dict[int, float], list[tuple[int, float, float]]]:
    """Compute cumulative P(fill | r, H) directly per horizon.

    When enforce_monotone=True, applies true isotonic regression (PAVA) across
    horizons so P(fill | r, H=1) <= P(fill | r, H=3) <= P(fill | r, H=5) <= P(fill | r, H=20).
    """
    if model_bundle is None:
        raise ValueError("model_bundle must be provided")

    h_vals = sorted(int(h) for h in horizons)
    raw_probs = _predict_raw_fill_probabilities(
        r, features, horizons=tuple(h_vals), model_bundle=model_bundle
    )

    violations: list[tuple[int, float, float]] = []
    if enforce_monotone and len(h_vals) > 1:
        probs_arr = np.array([raw_probs[h] for h in h_vals], dtype=float)
        result = enforce_monotonicity(probs_arr, h_vals, mode="isotonic")
        fill_probs = {h: float(fx) for h, fx in zip(h_vals, result.fixed_probs)}
        violations = result.violations
    else:
        fill_probs = raw_probs

    if return_violations:
        return fill_probs, violations
    return fill_probs


def compute_fill_probabilities_grid(
    rates: np.ndarray | list[float],
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any] | None = None,
    enforce_monotone: bool = True,
) -> np.ndarray:
    """Vectorized batch evaluation of P(fill | r, H) over a grid of rates r.

    Parameters
    ----------
    rates : array-like of shape (n_rates,)
        Ask rates to evaluate.
    features : array-like of shape (1, n_feat) or (n_feat,)
        Single observation feature vector (without rate column).
    horizons : tuple[int, ...]
        Horizons to evaluate (output columns match sorted(horizons)).
    model_bundle : dict
        Trained hazard-rate model bundle.
    enforce_monotone : bool
        If True, enforces both non-decreasing in H (isotonic) and
        non-increasing in r (isotonic decreasing).

    Returns
    -------
    np.ndarray of shape (n_rates, len(horizons))
    """
    if model_bundle is None:
        raise ValueError("model_bundle must be provided")

    rates_arr = np.asarray(rates, dtype=float).ravel()
    n_rates = rates_arr.shape[0]
    h_vals = sorted(int(h) for h in horizons)
    n_h = len(h_vals)

    if n_rates == 0:
        return np.zeros((0, n_h), dtype=float)

    X = _as_feature_array(features)
    if X.shape[0] != 1:
        X = X[:1]
    X_tiled = np.repeat(X, n_rates, axis=0)
    X_grid = np.hstack([rates_arr.reshape(-1, 1), X_tiled])

    probs = np.zeros((n_rates, n_h), dtype=float)
    for j, h in enumerate(h_vals):
        clf = model_bundle["classifiers"].get(str(h))
        if clf is None:
            raise KeyError(f"No trained classifier for horizon H={h}")
        probs[:, j] = np.clip(clf.predict_proba(X_grid)[:, 1], 0.0, 1.0)

    if enforce_monotone:
        # 1) Non-decreasing across horizons H for each rate r.
        if n_h > 1:
            for i in range(n_rates):
                probs[i, :] = enforce_monotonicity(
                    probs[i, :], h_vals, mode="isotonic"
                ).fixed_probs
        # 2) Non-increasing across ask rate r for each horizon H.
        if n_rates > 1:
            for j in range(n_h):
                probs[:, j] = enforce_monotone_decreasing(probs[:, j], rates_arr)
        # 3) Re-verify non-decreasing across H after r-axis projection.
        if n_h > 1:
            for i in range(n_rates):
                probs[i, :] = enforce_monotonicity(
                    probs[i, :], h_vals, mode="isotonic"
                ).fixed_probs

    return probs


def compute_hazard_rates(
    r: float,
    features: np.ndarray | pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    model_bundle: dict[str, Any] | None = None,
) -> dict[int, float]:
    """Compute discrete interval conditional hazard rates lambda_k(r, X).

    Derived from isotonic cumulative fill probabilities P(fill | r, H_k):
        lambda_k = (P(H_k) - P(H_{k-1})) / (1 - P(H_{k-1})), with P(H_0) = 0.
    Satisfies P(fill | r, H_k) = 1 - prod_{j=1}^{k} (1 - lambda_j).
    """
    if model_bundle is None:
        raise ValueError("model_bundle must be provided (trained per-horizon classifiers)")

    h_vals = sorted(int(h) for h in horizons)
    cum_probs = compute_fill_probability(
        r,
        features,
        horizons=tuple(h_vals),
        model_bundle=model_bundle,
        enforce_monotone=True,
    )
    hazard_rates: dict[int, float] = {}
    prev_p = 0.0
    for h in h_vals:
        p = cum_probs[h]
        denom = 1.0 - prev_p
        lam = (p - prev_p) / denom if denom > 1e-12 else 0.0
        hazard_rates[h] = float(np.clip(lam, 0.0, 1.0))
        prev_p = p
    return hazard_rates


def _build_classifier_pipeline(base_model: str) -> Pipeline:
    """Build preprocessing + classifier pipeline for training-serving parity."""
    if base_model == "logistic":
        clf: Any = LogisticRegression(
            max_iter=500,
            C=1.0,
            random_state=RANDOM_STATE,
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
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def _compute_feature_medians(X_arr: np.ndarray) -> np.ndarray:
    """Compute per-column finite median, replacing all-NaN columns with 0.0."""
    with np.errstate(all="ignore"):
        med = np.nanmedian(X_arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(float)


def train_hazard_rate_model(
    X: np.ndarray | pd.DataFrame,
    y_dict: dict[int, np.ndarray],
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    base_model: str = "logistic",
    rates: np.ndarray | None = None,
    max_rates_dict: dict[int, np.ndarray] | None = None,
    rate_grid: tuple[float, ...] | list[float] = DEFAULT_RATE_GRID,
    max_train_rows: int | None = 12000,
    feature_columns: list[str] | None = None,
    train_end: str | None = None,
) -> dict[str, Any]:
    """Train per-horizon fill-probability classifiers with embedded preprocessing.

    Two supported modes:
    1. **Rate-grid expansion mode** (recommended; when ``max_rates_dict`` is
       provided): expands each valid row ``i`` across ``rate_grid`` and defines
       the leak-free binary label
           ``y(i, r) = int((has_fill_H[i] == 1) and (max_rate_H[i] >= r))``.
    2. **Pre-expanded mode** (when ``max_rates_dict`` is None and ``rates`` is
       provided): fits directly on ``[rates, X] -> y_dict[H]`` (useful for
       synthetic unit tests).

    Every horizon classifier is a ``sklearn.pipeline.Pipeline`` combining
    ``SimpleImputer(strategy="median") + StandardScaler() + Classifier``.
    The training median feature vector (``feature_medians``) is stored in the
    returned bundle for downstream callers.
    """
    X_raw = _as_feature_array(X)
    n_base_features = X_raw.shape[1]
    feature_medians = _compute_feature_medians(X_raw)
    rate_grid_arr = np.asarray(rate_grid, dtype=float).ravel()

    rng = np.random.default_rng(RANDOM_STATE)
    classifiers: dict[str, Any] = {}
    rate_coefs: dict[str, float] = {}

    for h in horizons:
        key = str(h)
        y_raw = np.asarray(y_dict[h], dtype=float).ravel()
        if y_raw.shape[0] != X_raw.shape[0]:
            raise ValueError(
                f"y_dict[{h}] length {y_raw.shape[0]} != X rows {X_raw.shape[0]}"
            )

        if max_rates_dict is not None:
            max_rate = np.asarray(max_rates_dict[h], dtype=float).ravel()
            if max_rate.shape[0] != X_raw.shape[0]:
                raise ValueError(
                    f"max_rates_dict[{h}] length {max_rate.shape[0]} != X rows {X_raw.shape[0]}"
                )
            valid_idx = np.flatnonzero(np.isfinite(y_raw))
            if valid_idx.size < 10:
                prior = float(np.nanmean(y_raw[valid_idx])) if valid_idx.size > 0 else 0.5
                classifiers[key] = _ConstantClassifier(prior=prior)
                continue

            if max_train_rows is not None and valid_idx.size > max_train_rows:
                valid_idx = np.sort(
                    rng.choice(valid_idx, size=max_train_rows, replace=False)
                )

            X_sub = X_raw[valid_idx]
            has_fill_sub = y_raw[valid_idx]
            max_rate_sub = max_rate[valid_idx]

            n_sub = X_sub.shape[0]
            n_grid = rate_grid_arr.shape[0]

            # Vectorized rate-grid expansion: (n_sub * n_grid, 1 + n_base_features)
            X_exp = np.repeat(X_sub, n_grid, axis=0)
            r_exp = np.tile(rate_grid_arr, n_sub).reshape(-1, 1)
            X_fit = np.hstack([r_exp, X_exp])

            y_matrix = (
                (has_fill_sub[:, None] == 1.0)
                & np.isfinite(max_rate_sub[:, None])
                & (max_rate_sub[:, None] >= rate_grid_arr[None, :])
            )
            y_fit = y_matrix.ravel().astype(float)
        else:
            if rates is not None:
                rates_arr = np.asarray(rates, dtype=float).ravel()
                if rates_arr.shape[0] != X_raw.shape[0]:
                    raise ValueError(
                        f"rates length {rates_arr.shape[0]} != X rows {X_raw.shape[0]}"
                    )
                X_full = np.hstack([rates_arr.reshape(-1, 1), X_raw])
            else:
                X_full = X_raw

            mask = np.isfinite(y_raw)
            if mask.sum() < 10:
                prior = float(np.nanmean(y_raw[mask])) if mask.any() else 0.5
                classifiers[key] = _ConstantClassifier(prior=prior)
                continue
            X_fit = X_full[mask]
            y_fit = y_raw[mask]

        unique_classes = np.unique(y_fit)
        if unique_classes.size < 2:
            classifiers[key] = _ConstantClassifier(prior=float(unique_classes[0]))
            continue

        pipe = _build_classifier_pipeline(base_model)
        pipe.fit(X_fit, y_fit)
        classifiers[key] = pipe

        clf_step = pipe.named_steps["clf"]
        if hasattr(clf_step, "coef_"):
            rate_coefs[key] = float(clf_step.coef_[0, 0])

    # Build unified feature_columns list (always starting with "rate").
    if feature_columns is None:
        default_cols = list_feature_columns(LOOKBACK_WINDOWS)
        if len(default_cols) == n_base_features:
            base_cols = list(default_cols)
        else:
            base_cols = [f"f{i}" for i in range(n_base_features)]
    else:
        base_cols = list(feature_columns)
        if base_cols and base_cols[0] == "rate":
            base_cols = base_cols[1:]

    rate_prepended = (max_rates_dict is not None) or (rates is not None)
    full_feature_cols = (["rate"] + base_cols) if rate_prepended else base_cols
    n_features = n_base_features + (1 if rate_prepended else 0)

    bundle: dict[str, Any] = {
        "schema_version": 2,
        "base_model": base_model,
        "horizons": [int(h) for h in horizons],
        "n_features": n_features,
        "feature_columns": full_feature_cols,
        "feature_medians": feature_medians.tolist(),
        "rate_grid": rate_grid_arr.tolist() if max_rates_dict is not None else None,
        "rate_coefs": rate_coefs,
        "train_end": train_end,
        "classifiers": classifiers,
        "random_state": RANDOM_STATE,
        "rate_prepended": rate_prepended,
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
    "DEFAULT_RATE_GRID",
    "HazardRateModel",
    "compute_hazard_rates",
    "compute_fill_probability",
    "compute_fill_probabilities_grid",
    "train_hazard_rate_model",
    "save_hazard_rate_model",
    "load_hazard_rate_model",
    "enforce_monotonicity",
    "enforce_monotone_decreasing",
    "isotonic_project",
    "MonotonicProjectionResult",
]
