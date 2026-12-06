"""跨週期風險函數模型自動化測試 (GAME-01).

驗證：
1. 跨週期單調性：對任一 r，P(fill | r, H) 在 H ∈ {1, 3, 5, 20} 上單調非遞減（預設 isotonic PAVA）。
2. 跨利率單調性：對任一 H，P(fill | r, H) 在利率網格上單調非遞增，且 rate 係數嚴格為負。
3. 內嵌前處理管線：SimpleImputer + StandardScaler 能處理 NaN 與極大尺度特徵（1e9）。
4. 無目標洩漏（rate-grid expansion）與 feature_medians 儲存。
5. 模型匯出與重新載入可重現。
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import (
    DEFAULT_RATE_GRID,
    compute_fill_probability,
    compute_hazard_rates,
    enforce_monotone_decreasing,
    enforce_monotonicity,
    load_hazard_rate_model,
    save_hazard_rate_model,
    train_hazard_rate_model,
)
from game.monotonic_projection import isotonic_project


HORIZONS = (1, 3, 5, 20)


def _make_rate_grid_training_data(
    n_samples: int = 300, seed: int = 20250101
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build synthetic training data with realistic (has_fill_H, max_rate_H), NaNs, and large-scale features."""
    rng = np.random.default_rng(seed)
    n_features = 8
    X = rng.normal(size=(n_samples, n_features))
    # Inject large-scale feature (like sbl_cum_shares_240d ~ 1e9) and NaNs.
    X[:, 2] = np.abs(X[:, 2]) * 1e9
    X[rng.random(X.shape) < 0.05] = np.nan

    y_dict: dict[int, np.ndarray] = {}
    max_rates_dict: dict[int, np.ndarray] = {}
    latent_rate = np.clip(3.5 + 1.5 * np.nan_to_num(X[:, 0]) + rng.normal(0, 1.0, n_samples), 0.2, 16.0)
    base_fill_prob = 1.0 / (1.0 + np.exp(-(np.nan_to_num(X[:, 1]) * 0.6)))

    for h in HORIZONS:
        # Longer H -> higher probability of fill and higher max clearing rate.
        p_fill = np.clip(base_fill_prob + 0.03 * h, 0.15, 0.95)
        has_fill = (rng.random(n_samples) < p_fill).astype(float)
        max_rate = np.where(
            has_fill == 1.0,
            np.clip(latent_rate + 0.12 * h + rng.normal(0, 0.5, n_samples), 0.1, 16.0),
            np.nan,
        )
        y_dict[h] = has_fill
        max_rates_dict[h] = max_rate
    return X, y_dict, max_rates_dict


def test_monotonic_projection_default_is_isotonic() -> None:
    probs = np.array([0.9, 0.5, 0.7, 0.3], dtype=float)
    fixed = enforce_monotonicity(probs, [1, 3, 5, 20])
    assert fixed.mode == "isotonic"
    assert np.all(np.diff(fixed.fixed_probs) >= -1e-12)
    assert len(fixed.violations) > 0
    # True PAVA averages violations rather than inflating everything to 0.9.
    assert fixed.fixed_probs[-1] < 0.9

    # Explicit cumulative-max projection mode still supported.
    cum = enforce_monotonicity(probs, [1, 3, 5, 20], mode="projection")
    assert cum.mode == "projection"
    assert cum.fixed_probs[0] == pytest.approx(0.9)
    assert cum.fixed_probs[-1] == pytest.approx(0.9)


def test_isotonic_projection_and_decreasing_in_rate() -> None:
    probs = np.array([0.9, 0.5, 0.7, 0.3], dtype=float)
    fixed = isotonic_project(probs, [1, 3, 5, 20])
    assert np.all(np.diff(fixed.fixed_probs) >= -1e-12)
    assert fixed.mode == "isotonic"

    rate_probs = np.array([0.7, 0.8, 0.4, 0.5, 0.1], dtype=float)
    dec = enforce_monotone_decreasing(rate_probs, [1.0, 2.0, 4.0, 6.0, 10.0])
    assert np.all(np.diff(dec) <= 1e-12)
    assert np.all((dec >= 0.0) & (dec <= 1.0))


def test_rate_grid_training_negative_rate_coef_and_monotonicity(tmp_path: Path) -> None:
    X, y_dict, max_rates_dict = _make_rate_grid_training_data()
    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
        rate_grid=DEFAULT_RATE_GRID,
    )

    assert "feature_medians" in bundle
    assert len(bundle["feature_medians"]) == X.shape[1]
    assert np.all(np.isfinite(bundle["feature_medians"]))
    assert bundle["feature_columns"][0] == "rate"
    assert bundle["n_features"] == X.shape[1] + 1

    # Strictly negative rate coefficient for all horizons (higher ask -> lower fill prob).
    for h in HORIZONS:
        assert bundle["rate_coefs"][str(h)] < 0.0, f"H={h} rate_coef not negative"

    # Monotone non-decreasing in H for single r.
    x_row = np.asarray(bundle["feature_medians"], dtype=float).reshape(1, -1)
    probs = compute_fill_probability(3.0, x_row, horizons=HORIZONS, model_bundle=bundle)
    vals = [probs[h] for h in HORIZONS]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert np.all(np.diff(vals) >= -1e-12), f"not monotone in H: {vals}"

    # Discrete interval hazards reconstruct cumulative fill probabilities.
    hazards = compute_hazard_rates(3.0, x_row, horizons=HORIZONS, model_bundle=bundle)
    surv = 1.0
    for h in HORIZONS:
        assert 0.0 <= hazards[h] <= 1.0
        surv *= 1.0 - hazards[h]
        assert (1.0 - surv) == pytest.approx(probs[h], abs=1e-10)

    # Export + reload reproducibility.
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    loaded = load_hazard_rate_model(pkl_path)
    probs2 = compute_fill_probability(3.0, x_row, horizons=HORIZONS, model_bundle=loaded)
    for h in HORIZONS:
        assert probs2[h] == pytest.approx(probs[h], abs=1e-12)


def test_pipeline_monotone_in_rate_and_H_and_uses_medians(tmp_path: Path) -> None:
    X, y_dict, max_rates_dict = _make_rate_grid_training_data()
    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
    )
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)

    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    # features=None uses bundle feature_medians (matches passing feature_medians explicitly).
    med = np.asarray(bundle["feature_medians"], dtype=float).reshape(1, -1)
    res_none = pipeline.predict(r=4.0, features=None, H=5)
    res_med = pipeline.predict(r=4.0, features=med, H=5)
    assert res_none.fill_probability == pytest.approx(res_med.fill_probability, abs=1e-12)
    assert set(res_none.all_horizons.keys()) == set(HORIZONS)

    # Batch scan over rates: non-decreasing in H AND non-increasing in r.
    rates = np.array([0.5, 2.0, 5.0, 10.0, 16.0])
    out = pipeline.scan_rates(rates, features=None)
    assert out.shape == (len(rates), len(HORIZONS))
    for i in range(len(rates)):
        assert np.all(np.diff(out[i, :]) >= -1e-12), f"not monotone in H at r={rates[i]}"
    for j in range(len(HORIZONS)):
        assert np.all(np.diff(out[:, j]) <= 1e-12), f"not non-increasing in r at H={HORIZONS[j]}"
    # Fill probability at 16% must be strictly lower than at 0.5%.
    for j in range(len(HORIZONS)):
        assert out[-1, j] < out[0, j]


def test_model_export_roundtrip(tmp_path: Path) -> None:
    X, y_dict, max_rates_dict = _make_rate_grid_training_data()
    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
    )
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    assert pkl_path.exists()

    loaded = joblib.load(pkl_path)
    assert "classifiers" in loaded
    assert "feature_medians" in loaded
    assert set(str(h) for h in HORIZONS).issubset(set(loaded["classifiers"].keys()))

    r = 3.0
    x_row = X[0:1]
    p1 = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=bundle)
    p2 = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=loaded)
    for h in HORIZONS:
        assert p1[h] == pytest.approx(p2[h], abs=1e-12)


def test_train_hazard_rate_script_filters_pre_sbl_warmup() -> None:
    """Fix #1: train_hazard_rate.py must slice [folds[0].train_start, folds[-1].train_end]."""
    script_text = Path("train_hazard_rate.py").read_text(encoding="utf-8")
    assert "folds[0].train_start" in script_text
    assert 'df["trade_date"] >= train_start' in script_text
    assert 'df["trade_date"] <= train_end' in script_text
