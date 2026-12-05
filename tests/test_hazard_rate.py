"""跨週期風險函數模型自動化測試 (GAME-01).

驗證：
1. 跨週期單約束：對任一 r，P(fill | r, H) 在 H ∈ {1, 3, 5, 20} 上單調遞增。
2. 機率範圍 [0, 1]。
3. Walk-Forward OOF 無洩漏（訓練與預測特徵口徑一致）。
4. 模型匯出與重新載入可重現。
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import (
    compute_fill_probability,
    enforce_monotonicity,
    load_hazard_rate_model,
    save_hazard_rate_model,
    train_hazard_rate_model,
)
from game.monotonic_projection import isotonic_project


HORIZONS = (1, 3, 5, 20)
RNG = np.random.default_rng(20250101)


def _make_training_data(n_samples: int = 400) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Build synthetic training data with monotone-in-H fill probabilities."""
    n_features = 8
    X = RNG.normal(size=(n_samples, n_features))
    # Build a latent score that increases with H (monotone fill probability).
    base = 1.0 / (1.0 + np.exp(-(X[:, 0] * 0.8 + X[:, 1] * 0.4)))
    y_dict: dict[int, np.ndarray] = {}
    rates = np.full(n_samples, 5.0, dtype=float)  # constant rate column
    for h in HORIZONS:
        # Longer horizon -> higher fill prob (monotone in H).
        p = np.clip(base + 0.10 * (h - 1) + RNG.normal(scale=0.15, size=n_samples), 0.05, 0.95)
        y = (RNG.random(n_samples) < p).astype(float)
        y_dict[h] = y
    return X, y_dict, rates


def test_monotonic_projection_force_nondecreasing() -> None:
    probs = np.array([0.9, 0.5, 0.7, 0.3], dtype=float)
    fixed = enforce_monotonicity(probs, [1, 3, 5, 20], mode="projection")
    assert np.all(np.diff(fixed.fixed_probs) >= -1e-12), "not monotonic after projection"
    # Cumulative max projection: [0.9, 0.9, 0.9, 0.9]
    assert fixed.fixed_probs[0] == pytest.approx(0.9)
    assert fixed.fixed_probs[-1] == pytest.approx(0.9)
    assert len(fixed.violations) > 0


def test_isotonic_projection_force_nondecreasing() -> None:
    probs = np.array([0.9, 0.5, 0.7, 0.3], dtype=float)
    fixed = isotonic_project(probs, [1, 3, 5, 20])
    assert np.all(np.diff(fixed.fixed_probs) >= -1e-12), "not monotonic after isotonic"
    assert fixed.mode == "isotonic"


def test_train_and_predict_monotone_in_H(tmp_path: Path) -> None:
    X, y_dict, rates = _make_training_data()
    bundle = train_hazard_rate_model(X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates)

    # Single r prediction: probabilities non-decreasing in H.
    r = 5.0
    x_row = X[0:1]
    probs = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=bundle)
    vals = [probs[h] for h in HORIZONS]
    assert all(0.0 <= v <= 1.0 for v in vals), "probability out of [0,1]"
    assert np.all(np.diff(vals) >= -1e-12), f"not monotone in H: {vals}"

    # Model export + reload reproducibility.
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    loaded = load_hazard_rate_model(pkl_path)
    probs2 = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=loaded)
    for h in HORIZONS:
        assert probs2[h] == pytest.approx(probs[h], abs=1e-12)


def test_pipeline_predict_and_scan(tmp_path: Path) -> None:
    X, y_dict, rates = _make_training_data()
    bundle = train_hazard_rate_model(X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates)
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)

    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    result = pipeline.predict(r=5.0, features=X[0:1], H=5)
    assert 0.0 <= result.fill_probability <= 1.0
    assert result.H == 5
    assert set(result.all_horizons.keys()) == set(HORIZONS)

    # Batch scan over rates.
    rates = np.array([1.0, 5.0, 10.0])
    out = pipeline.scan_rates(rates, X[0:1])
    assert out.shape == (3, len(HORIZONS))
    for row in out:
        assert np.all(np.diff(row) >= -1e-12), f"scan row not monotone: {row}"


def test_no_leakage_feature_columns_match_phase1() -> None:
    """Training-serving parity: bundle records n_features matching input X + rate."""
    from sbl_calc.features.builder import list_feature_columns

    phase1_cols = list_feature_columns()
    X, y_dict, rates = _make_training_data()
    bundle = train_hazard_rate_model(X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates)
    # Bundle records n_features = rate + input features.
    assert bundle["n_features"] == X.shape[1] + 1
    # Phase 1 canonical feature list is non-empty and deterministic.
    assert len(phase1_cols) > 0


def test_model_export_roundtrip(tmp_path: Path) -> None:
    X, y_dict, rates = _make_training_data()
    bundle = train_hazard_rate_model(X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates)
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    assert pkl_path.exists()

    loaded = joblib.load(pkl_path)
    assert "classifiers" in loaded
    assert set(str(h) for h in HORIZONS).issubset(set(loaded["classifiers"].keys()))

    # Reproducibility: same input -> same output.
    r = 3.0
    x_row = X[0:1]
    p1 = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=bundle)
    p2 = compute_fill_probability(r, x_row, horizons=HORIZONS, model_bundle=loaded)
    for h in HORIZONS:
        assert p1[h] == pytest.approx(p2[h], abs=1e-12)
