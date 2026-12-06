"""期望收益目標函數與最佳化測試 (GAME-02).

驗證：
1. 單位一致性：E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H)，
   且 c(H) = annual_rate_pct * (H / expected_loan_days)。
2. 實測特徵傳遞：傳入不同特徵向量會改變期望收益與最佳利率；features=None 使用 feature_medians。
3. 最佳化收斂：r*(H) 嚴格落在 (0.01%, 20%) 非退化區間，golden 與 grid 一致。
4. 分位策略合理性：保守利率 <= 平衡利率 <= 積極利率，成交機率相反（保守 >= 平衡 >= 積極），且具 ER >= 0 護欄。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from game.expected_return import (
    ExpectedReturn,
    ExpectedReturnModel,
    OpportunityCostModel,
)
from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import DEFAULT_RATE_GRID, save_hazard_rate_model, train_hazard_rate_model
from game.optimizer import (
    OptimalRate,
    golden_section_search,
    grid_search,
    optimize_all_horizons,
    optimize_r,
)
from game.quantile_strategy import (
    DEFAULT_QUANTILES,
    QuantileStrategy,
    build_all_horizons_strategies,
    build_quantile_strategies,
)


HORIZONS = (1, 3, 5, 20)


def _make_model_bundle(tmp_path: Path, n_features: int = 5, seed: int = 20250101) -> Path:
    """Build a realistic rate-grid-trained hazard-rate model bundle."""
    rng = np.random.default_rng(seed)
    n_samples = 300
    X = rng.normal(size=(n_samples, n_features))
    latent_rate = np.clip(4.0 + 1.8 * X[:, 0] + rng.normal(0, 1.0, n_samples), 0.3, 15.0)
    y_dict: dict[int, np.ndarray] = {}
    max_rates_dict: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        p_fill = np.clip(0.55 + 0.02 * h + 0.1 * X[:, 1], 0.15, 0.95)
        has_fill = (rng.random(n_samples) < p_fill).astype(float)
        max_rate = np.where(
            has_fill == 1.0,
            np.clip(latent_rate + 0.10 * h + rng.normal(0, 0.4, n_samples), 0.2, 16.0),
            np.nan,
        )
        y_dict[h] = has_fill
        max_rates_dict[h] = max_rate
    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
        rate_grid=DEFAULT_RATE_GRID,
    )
    pkl_path = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl_path)
    return pkl_path


def test_expected_return_unit_consistency() -> None:
    """E[R_ann] = P(fill) * r - (1 - P(fill)) * annual_rate_pct * (H / expected_loan_days)."""
    cost_model = OpportunityCostModel(annual_rate_pct=2.0, expected_loan_days=20.0)
    assert cost_model(1) == pytest.approx(0.1, abs=1e-12)
    assert cost_model(5) == pytest.approx(0.5, abs=1e-12)
    assert cost_model(20) == pytest.approx(2.0, abs=1e-12)
    # Waiting longer (H=20 vs H=1) properly scales opportunity cost.
    assert cost_model(20) > cost_model(5) > cost_model(1)

    class StubPipeline:
        horizons = (1, 3, 5, 20)

        def predict(self, r, features=None, H=None, enforce_monotone=True):
            from game.fill_probability import FillProbabilityResult

            p = float(np.clip(0.5 + 0.01 * H - 0.02 * (r - 5.0), 0.0, 1.0))
            return FillProbabilityResult(
                r=float(r), H=int(H), fill_probability=p, all_horizons={}
            )

        def scan_rates(self, rates, features=None, H=None, enforce_monotone=True):
            return np.array(
                [self.predict(float(r), features=features, H=H).fill_probability for r in rates]
            )

    model = ExpectedReturnModel(StubPipeline(), cost_model=cost_model)
    er = model.expected_return(r=5.0, H=5)
    assert isinstance(er, ExpectedReturn)
    expected = er.fill_probability * 5.0 - (1.0 - er.fill_probability) * cost_model(5)
    assert er.expected_return == pytest.approx(expected, abs=1e-12)
    assert 0.0 <= er.fill_probability <= 1.0

    arr = model.expected_return_array([3.0, 5.0, 7.0], H=5)
    assert arr[1] == pytest.approx(er.expected_return, abs=1e-12)


def test_golden_section_and_grid_converge() -> None:
    f = lambda x: -(x - 3.0) ** 2 + 10.0
    x_opt, f_opt = golden_section_search(f, 0.0, 10.0)
    assert x_opt == pytest.approx(3.0, abs=1e-4)
    assert f_opt == pytest.approx(10.0, abs=1e-4)

    f2 = lambda x: -(x - 7.5) ** 2 + 5.0
    x_g, f_g = golden_section_search(f2, 0.0, 15.0)
    x_gr, f_gr = grid_search(f2, 0.0, 15.0, n_points=1001)
    assert abs(f_g - f_gr) < 1e-2


def test_optimize_r_non_degenerate_and_feature_sensitive(tmp_path: Path) -> None:
    """r*(H) stays strictly interior (non-degenerate) and responds to real features."""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)

    for h in HORIZONS:
        opt_g = optimize_r(model, h, method="golden")
        opt_gr = optimize_r(model, h, method="grid")
        assert isinstance(opt_g, OptimalRate)
        # Non-degenerate: must not collapse to 0.01% or 20.0%.
        assert 0.2 < opt_g.r_star < 18.0, f"degenerate r* for H={h}: {opt_g.r_star}"
        assert opt_g.expected_return_max > 0.0
        assert opt_g.r_star == pytest.approx(opt_gr.r_star, abs=0.25)
        assert opt_g.expected_return_max == pytest.approx(
            opt_gr.expected_return_max, abs=0.05
        )

    # Feature sensitivity: high-rate feature vs low-rate feature yields different r*.
    f_low = np.array([[-2.5, 0.0, 0.0, 0.0, 0.0]])
    f_high = np.array([[2.5, 0.0, 0.0, 0.0, 0.0]])
    opt_low = optimize_r(model, 5, features=f_low)
    opt_high = optimize_r(model, 5, features=f_high)
    assert opt_high.r_star > opt_low.r_star


def test_quantile_strategy_ordering_and_er_guardrail(tmp_path: Path) -> None:
    """Fix #2: 保守利率 <= 平衡利率 <= 積極利率；成交機率相反（保守 >= 平衡 >= 積極）；且全策略 ER >= 0 非退化。"""
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)
    for h in HORIZONS:
        strategies = build_quantile_strategies(model, h)
        cons = strategies["conservative"]
        bal = strategies["balanced"]
        agg = strategies["aggressive"]
        assert cons.r_recommended <= bal.r_recommended <= agg.r_recommended, (
            f"H={h}: expected conservative ({cons.r_recommended}) <= balanced ({bal.r_recommended}) <= aggressive ({agg.r_recommended})"
        )
        assert cons.expected_fill_rate >= bal.expected_fill_rate >= agg.expected_fill_rate, (
            f"H={h}: expected fill rates conservative >= balanced >= aggressive, got "
            f"{cons.expected_fill_rate}, {bal.expected_fill_rate}, {agg.expected_fill_rate}"
        )
        assert agg.r_recommended > cons.r_recommended, (
            f"H={h}: aggressive rate must strictly exceed conservative rate"
        )
        for s in strategies.values():
            assert isinstance(s, QuantileStrategy)
            assert 0.01 < s.r_recommended < 20.0, f"degenerate strategy {s}"
            assert 0.0 <= s.expected_fill_rate <= 1.0
            assert s.expected_return >= 0.0, f"negative ER in {s}"


def test_quantile_default_quantiles() -> None:
    assert DEFAULT_QUANTILES["conservative"] == 0.10
    assert DEFAULT_QUANTILES["balanced"] == 0.50
    assert DEFAULT_QUANTILES["aggressive"] == 0.90


def test_optimize_all_horizons_and_json_export(tmp_path: Path) -> None:
    pkl_path = _make_model_bundle(tmp_path)
    pipeline = FillProbabilityPipeline.from_model_path(pkl_path)
    model = ExpectedReturnModel(pipeline)

    result = optimize_all_horizons(model)
    assert set(result.keys()) == set(HORIZONS)
    strategies_by_h = build_all_horizons_strategies(model)

    out: dict[str, Any] = {}
    for h in HORIZONS:
        out[str(h)] = {
            "optimal_rate": {
                "r_star": result[h].r_star,
                "expected_return_max": result[h].expected_return_max,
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
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {str(h) for h in HORIZONS}
    for h in HORIZONS:
        assert set(loaded[str(h)]["strategies"].keys()) == {
            "conservative",
            "balanced",
            "aggressive",
        }
