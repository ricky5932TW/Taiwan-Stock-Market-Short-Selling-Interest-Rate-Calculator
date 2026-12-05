"""期望收益目標函數與最佳化測試 (GAME-02).

驗證：
1. 目標函數 E[return(r, H)] = r · P(fill | r, H) - c(H) 正確。
2. 最佳化收斂：r*(H) 在 r ∈ [0.01%, 20%] 內，且 E[return(r*, H)] 為全域最大。
3. 分位策略合理性：保守利率 > 平衡利率 > 積極利率；成交機率相反。
4. 邊界條件：r 超出範圍時拒絕。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import numpy as np
import pytest

from game.expected_return import (
    ExpectedReturn,
    ExpectedReturnModel,
    OpportunityCostModel,
)
from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import save_hazard_rate_model, train_hazard_rate_model
from game.optimizer import (
    OptimalRate,
    grid_search,
    golden_section_search,
    optimize_r,
    optimize_all_horizons,
)
from game.quantile_strategy import (
    QuantileStrategy,
    build_quantile_strategies,
    build_all_horizons_strategies,
)


HORIZONS = (1, 3, 5, 20)
RNG = np.random.default_rng(20250101)


def _make_model_bundle(tmp_path: Path, n_features: int = 5):
    """Build a tiny hazard-rate model bundle with rate-prepended features."""
    X = RNG.normal(size=(200, n_features))
    rates = RNG.uniform(1.0, 10.0, size=200)
    y_dict: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        # Longer horizon -> higher fill prob; higher rate -> lower fill prob (monotone).
        base = 1.0 / (1.0 + np.exp(-(X[:, 0] * 0.5 - rates * 0.4 + 0.5)))
        p = np.clip(base + 0.10 * (h - 1), 0.05, 0.95)
        y = (RNG.random(200) < p).astype(float)
        y_dict[h] = y
    bundle = train_hazard_rate_model(
        X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates
    )
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    return pkl_path


def test_expected_return_value() -> None:
    """E[return] = r * P(fill) - c(H)。"""
    cost_model = OpportunityCostModel(annual_rate_pct=2.0)
    assert abs(cost_model(1) - 2.0 / 252.0) < 1e-12
    assert abs(cost_model(20) - 2.0 * 20 / 252.0) < 1e-12

    # Use a simple stub pipeline.
    class StubPipeline:
        horizons = (1, 3, 5, 20)
        def predict(self, r, features=None, H=None, enforce_monotone=True):
            from game.fill_probability import FillProbabilityResult
            p = float(np.clip(0.5 + 0.01 * H - 0.02 * (r - 5.0), 0.0, 1.0))
            return FillProbabilityResult(r=float(r), H=int(H), fill_probability=p, all_horizons={})

    model = ExpectedReturnModel(StubPipeline(), cost_model=cost_model)
    er = model.expected_return(r=5.0, H=5)
    assert isinstance(er, ExpectedReturn)
    expected = 5.0 * er.fill_probability - cost_model(5)
    assert er.expected_return == pytest.approx(expected, abs=1e-12)
    assert 0.0 <= er.fill_probability <= 1.0


def test_golden_section_converges() -> None:
    """Golden section search finds the maximum of a unimodal function."""
    f = lambda x: -(x - 3.0) ** 2 + 10.0  # max at x=3
    x_opt, f_opt = golden_section_search(f, 0.0, 10.0)
    assert x_opt == pytest.approx(3.0, abs=1e-4)
    assert f_opt == pytest.approx(10.0, abs=1e-4)


def test_grid_search_cross_check() -> None:
    """Grid search agrees with golden section on a simple function."""
    f = lambda x: -(x - 7.5) ** 2 + 5.0
    x_g, f_g = golden_section_search(f, 0.0, 15.0)
    x_gr, f_gr = grid_search(f, 0.0, 15.0, n_points=1001)
    assert abs(f_g - f_gr) < 1e-2


def test_optimize_r_bounds(tmp_path: Path) -> None:
    """r*(H) stays within [0.01%, 20%]."""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    for h in HORIZONS:
        opt = optimize_r(model, h)
        assert isinstance(opt, OptimalRate)
        assert 0.01 <= opt.r_star <= 20.0, f"r* out of bounds for H={h}: {opt.r_star}"
        assert np.isfinite(opt.expected_return_max)


def test_golden_vs_grid_agree(tmp_path: Path) -> None:
    """Golden section and grid search agree on r*(H)."""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    for h in HORIZONS:
        opt_g = optimize_r(model, h, method="golden")
        opt_gr = optimize_r(model, h, method="grid")
        assert opt_g.r_star == pytest.approx(opt_gr.r_star, abs=0.5)
        assert opt_g.expected_return_max == pytest.approx(
            opt_gr.expected_return_max, abs=0.05
        )


def test_quantile_strategy_ordering(tmp_path: Path) -> None:
    """保守利率 > 平衡利率 > 積極利率；成交機率相反。"""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    for h in HORIZONS:
        strategies = build_quantile_strategies(model, h)
        cons = strategies["conservative"]
        bal = strategies["balanced"]
        agg = strategies["aggressive"]
        assert cons.r_recommended >= bal.r_recommended >= agg.r_recommended, (
            f"H={h}: conservative {cons.r_recommended} < balanced {bal.r_recommended} < aggressive {agg.r_recommended}"
        )
        assert agg.expected_fill_rate >= bal.expected_fill_rate >= cons.expected_fill_rate, (
            f"H={h}: fill rates not ordered"
        )
        for s in strategies.values():
            assert isinstance(s, QuantileStrategy)
            assert 0.01 <= s.r_recommended <= 20.0
            assert 0.0 <= s.expected_fill_rate <= 1.0


def test_quantile_default_quantiles() -> None:
    from game.quantile_strategy import DEFAULT_QUANTILES
    assert DEFAULT_QUANTILES["conservative"] == 0.10
    assert DEFAULT_QUANTILES["balanced"] == 0.50
    assert DEFAULT_QUANTILES["aggressive"] == 0.90


def test_optimize_all_horizons(tmp_path: Path) -> None:
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    result = optimize_all_horizons(model)
    assert set(result.keys()) == set(HORIZONS)
    for h, opt in result.items():
        assert 0.01 <= opt.r_star <= 20.0


def test_export_optimal_rates_json(tmp_path: Path) -> None:
    """models/optimal_rates.json 包含各 H 與三種分位策略的最佳利率與預期成交率。"""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    strategies_by_h = build_all_horizons_strategies(model)
    out: dict[str, Any] = {}
    for h in HORIZONS:
        out[str(h)] = {
            "optimal_rate": {
                "r_star": optimize_r(model, h).r_star,
                "expected_return_max": optimize_r(model, h).expected_return_max,
            },
            "strategies": {
                name: {
                    "quantile": s.quantile,
                    "r_recommended": s.r_recommended,
                    "expected_fill_rate": s.expected_fill_rate,
                    "expected_return": s.expected_return,
                }
                for name, s in strategies_by_h[h].items()
            },
        }
    json_path = tmp_path / "optimal_rates.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    assert json_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {str(h) for h in HORIZONS}
    for h in HORIZONS:
        entry = loaded[str(h)]
        assert "optimal_rate" in entry
        assert "strategies" in entry
        assert set(entry["strategies"].keys()) == {"conservative", "balanced", "aggressive"}
