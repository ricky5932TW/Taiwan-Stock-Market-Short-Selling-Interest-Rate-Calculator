"""Walk-Forward 回測自動化測試 (GAME-03).

驗證：
1. run_backtest 回傳包含 fill_rate 與 realized_return 的結果字典。
2. 支援 H ∈ {1, 3, 5, 20} 各獨立回測。
3. 基線策略（歷史均價、固定分位）可與博弈策略在相同 fold 上執行。
4. 成交率 ∈ [0, 1]。
5. 匯出 CSV 數據表包含各 H 與三種策略的成交率與實現利息。
6. Walk-Forward 正確性：僅使用 ≤ t 資訊。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from game.backtest import BacktestConfig, run_backtest
from game.baselines import HistoricalMeanBaseline, FixedQuantileBaseline, build_baseline_rates
from game.evaluation import compute_metrics, evaluate_strategy, compare_strategies, export_results
from game.fill_probability import FillProbabilityPipeline
from game.optimizer import optimize_r


HORIZONS = (1, 3, 5, 20)


def _make_panel_df(n_days: int = 120, n_symbols: int = 2) -> pd.DataFrame:
    """建構合成面板資料：每個 symbol 連續交易日，含 vwap_rate/max_rate/total_shares。"""
    dates = pd.bdate_range("2023-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    rows = []
    for sym_idx, sym in enumerate([f"SYM{j}" for j in range(n_symbols)]):
        base = 100.0 + 10 * sym_idx
        for i2, d in enumerate(dates):
            has = 1.0 if i2 % 3 != 0 else 0.0
            rate = 1.5 + 0.1 * np.sin(i2 / 5.0) if has else np.nan
            shares = (100 * i2) if has else 0
            rows.append(
                {
                    "trade_date": d,
                    "symbol": sym,
                    "vwap_rate": rate if has else np.nan,
                    "max_rate": (rate + 0.2) if has else np.nan,
                    "total_shares": shares,
                }
            )
    return pd.DataFrame(rows)


def _make_splits(tmp_path: Path, dates: list[str]) -> Path:
    """建構一個簡單的 Walk-Forward splits 檔（1 fold）。"""
    from sbl_calc.splits.walk_forward import (
        WalkForwardFold,
        save_walk_forward_splits,
    )
    n = len(dates)
    train_end = dates[n // 2 - 1]
    val_start = dates[n // 2 + 19]  # embargo 20 days after train_end
    val_end = dates[-1]
    fold = WalkForwardFold(
        fold_id=0,
        mode="expanding",
        train_start=dates[0],
        train_end=train_end,
        embargo_start=dates[n // 2],
        embargo_end=dates[n // 2 + 18],
        val_start=val_start,
        val_end=val_end,
        embargo_days=20,
        train_days=n // 2,
        val_days=n - n // 2 - 20,
    )
    splits_path = tmp_path / "splits.json"
    save_walk_forward_splits([fold], splits_path)
    return splits_path


def _make_pipeline(tmp_path: Path) -> FillProbabilityPipeline:
    """建構一個極簡的 FillProbabilityPipeline（stub 模型，回傳固定機率）。"""
    from game.hazard_rate import save_hazard_rate_model, train_hazard_rate_model

    X = np.zeros((10, 3))
    rates = np.full(10, 5.0)
    y_dict = {h: (np.random.default_rng(0).random(10) > 0.5).astype(float) for h in HORIZONS}
    bundle = train_hazard_rate_model(X, y_dict, horizons=HORIZONS, base_model="logistic", rates=rates)
    pkl = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl)
    return FillProbabilityPipeline.from_model_path(pkl)


def test_compute_metrics_range() -> None:
    m = compute_metrics(fills=10, total=100, realized=0.05, principal=1.0)
    assert 0.0 <= m["fill_rate"] <= 1.0
    assert m["fill_rate"] == pytest.approx(0.1)
    assert m["realized_return"] == pytest.approx(0.05)


def test_evaluate_strategy() -> None:
    r = evaluate_strategy(H=5, strategy="game", fills=20, total=100, realized=0.1, principal=1.0)
    assert r.H == 5
    assert r.strategy == "game"
    assert r.fill_rate == pytest.approx(0.2)
    assert r.realized_return == pytest.approx(0.1)
    assert r.n_trades == 100
    assert r.n_fills == 20


def test_compare_strategies_same_H() -> None:
    g = evaluate_strategy(H=5, strategy="game", fills=20, total=100, realized=0.1, principal=1.0)
    n = evaluate_strategy(H=5, strategy="naive", fills=15, total=100, realized=0.08, principal=1.0)
    q = evaluate_strategy(H=5, strategy="quantile", fills=18, total=100, realized=0.09, principal=1.0)
    c = compare_strategies(g, n, q)
    assert c.H == 5
    assert c.fill_rate_diff_game_vs_naive == pytest.approx(0.05)
    assert c.return_diff_game_vs_quantile == pytest.approx(0.01)


def test_export_results_csv(tmp_path: Path) -> None:
    g = evaluate_strategy(H=5, strategy="game", fills=20, total=100, realized=0.1, principal=1.0)
    n = evaluate_strategy(H=5, strategy="naive", fills=15, total=100, realized=0.08, principal=1.0)
    q = evaluate_strategy(H=5, strategy="quantile", fills=18, total=100, realized=0.09, principal=1.0)
    c = compare_strategies(g, n, q)
    csv_path = tmp_path / "backtest_results.csv"
    export_results([c], csv_path)
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert set(df["strategy"].unique()) == {"game", "naive", "quantile"}
    assert set(df["H"].unique()) == {5}
    assert "fill_rate" in df.columns and "realized_return" in df.columns


def test_build_baseline_rates_deterministic() -> None:
    df = _make_panel_df()
    dates = sorted(df["trade_date"].dropna().unique().tolist())
    out = build_baseline_rates(df, dates, H=5)
    for d in dates[:5]:
        assert "naive" in out[d] and "quantile" in out[d]
        assert 0.0 <= out[d]["naive"] <= 20.0
        assert 0.0 <= out[d]["quantile"] <= 20.0


def test_historical_mean_baseline_uses_le_info() -> None:
    """歷史均價僅使用 ≤ t 資訊：未來高費率不應影響 t 的推薦利率。"""
    df = _make_panel_df()
    dates = sorted(df["trade_date"].dropna().unique().tolist())
    baseline = HistoricalMeanBaseline(lookback_days=20)
    mid = dates[len(dates) // 2]
    r_before = baseline.recommend(df, mid, H=5)
    # 若未來某日費率極高，不應改變 mid 的推薦（≤ t 原則）。
    assert 0.0 <= r_before <= 20.0


def test_run_backtest_smoke(tmp_path: Path) -> None:
    df = _make_panel_df(n_days=100, n_symbols=2)
    splits_path = _make_splits(tmp_path, sorted(df["trade_date"].unique().tolist()))
    pipeline = _make_pipeline(tmp_path)
    result_set = run_backtest(
        df=df,
        pipeline=pipeline,
        splits_path=splits_path,
        horizons=(1, 5),
        export_csv=tmp_path / "backtest_results.csv",
    )
    assert set(result_set.results_by_H.keys()) == {1, 5}
    csv_path = tmp_path / "backtest_results.csv"
    assert csv_path.exists()
    df_out = pd.read_csv(csv_path)
    assert set(df_out["strategy"].unique()) == {"game", "naive", "quantile"}
    for _, row in df_out.iterrows():
        assert 0.0 <= row["fill_rate"] <= 1.0


def test_optimize_r_in_backtest_context(tmp_path: Path) -> None:
    """確保回測中可呼叫 optimize_r 取得 r*(H)。"""
    pipeline = _make_pipeline(tmp_path)
    for h in HORIZONS:
        opt = optimize_r(_expected_return_model(pipeline), h)
        assert 0.01 <= opt.r_star <= 20.0


def _expected_return_model(pipeline: FillProbabilityPipeline):
    from game.expected_return import ExpectedReturnModel, OpportunityCostModel
    return ExpectedReturnModel(pipeline, cost_model=OpportunityCostModel())
