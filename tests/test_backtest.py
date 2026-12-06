"""Walk-Forward 回測自動化測試 (GAME-03).

驗證：
1. 未來擾動洩漏測試（Future-perturbation leakage test）：修改未來日期費率不得影響 <= t 基線推薦。
2. 缺失日期安全：FixedQuantileBaseline 與 HistoricalMeanBaseline 遇到缺失日期不拋 IndexError。
3. 個股隔離測試（Per-symbol isolation）：修改 SYM1 資料不得影響 SYM0 的基線與成交判定。
4. 單位本金實現報酬（Unit-principal realized return）：成交得 r，未成交得 0。
5. 嚴格 Walk-Forward 每 fold 重訓與 CSV 匯出。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from game.backtest import run_backtest
from game.baselines import (
    FixedQuantileBaseline,
    HistoricalMeanBaseline,
    build_baseline_rates,
    build_panel_baseline_rates,
)
from game.evaluation import (
    compare_strategies,
    compute_metrics,
    evaluate_strategy,
    export_results,
)
from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import DEFAULT_RATE_GRID, save_hazard_rate_model, train_hazard_rate_model
from game.optimizer import optimize_r


HORIZONS = (1, 3, 5, 20)


def _make_panel_df(n_days: int = 120, n_symbols: int = 2, with_features: bool = False) -> pd.DataFrame:
    """建構合成面板資料：每個 symbol 連續交易日，含 vwap_rate/max_rate/total_shares。"""
    rng = np.random.default_rng(20250101)
    dates = pd.bdate_range("2023-01-02", periods=n_days).strftime("%Y-%m-%d").tolist()
    rows = []
    for sym_idx, sym in enumerate([f"SYM{j}" for j in range(n_symbols)]):
        base_rate = 2.0 + 3.0 * sym_idx  # SYM0 ~ 2%, SYM1 ~ 5%
        for i2, d in enumerate(dates):
            has = 1.0 if i2 % 3 != 0 else 0.0
            rate = base_rate + 0.2 * np.sin(i2 / 5.0) if has else np.nan
            shares = (100 * (i2 + 1)) if has else 0
            row: dict[str, object] = {
                "trade_date": d,
                "symbol": sym,
                "vwap_rate": rate if has else np.nan,
                "max_rate": (rate + 0.3) if has else np.nan,
                "total_shares": shares,
            }
            if with_features:
                row["f0"] = float(sym_idx + rng.normal(0, 0.5))
                row["f1"] = float(rng.normal(0, 1.0))
                row["f2"] = float(rng.normal(0, 1.0))
            rows.append(row)
    df = pd.DataFrame(rows)
    if with_features:
        # Compute per-symbol forward targets cleanly.
        for h in (1, 5):
            hf_col = np.full(len(df), np.nan)
            mr_col = np.full(len(df), np.nan)
            for sym, grp in df.groupby("symbol", sort=False):
                idx = grp.index.to_numpy()
                mr = grp["max_rate"].to_numpy(dtype=float)
                sh = grp["total_shares"].to_numpy(dtype=float)
                valid = (sh > 0) & np.isfinite(mr)
                for i in range(len(idx) - h):
                    w_val = valid[i + 1 : i + h + 1]
                    if w_val.any():
                        hf_col[idx[i]] = 1.0
                        mr_col[idx[i]] = float(np.max(mr[i + 1 : i + h + 1][w_val]))
                    else:
                        hf_col[idx[i]] = 0.0
            df[f"target_has_fill_{h}"] = hf_col
            df[f"target_max_rate_{h}"] = mr_col
    return df


def _make_splits(tmp_path: Path, dates: list[str]) -> Path:
    from sbl_calc.splits.walk_forward import WalkForwardFold, save_walk_forward_splits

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
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y_dict = {h: (rng.random(120) > 0.3).astype(float) for h in HORIZONS}
    max_rates_dict = {
        h: np.where(y_dict[h] == 1.0, rng.uniform(1.0, 8.0, size=120), np.nan)
        for h in HORIZONS
    }
    bundle = train_hazard_rate_model(
        X,
        y_dict,
        horizons=HORIZONS,
        base_model="logistic",
        max_rates_dict=max_rates_dict,
        rate_grid=DEFAULT_RATE_GRID,
    )
    pkl = tmp_path / "hazard_rate_model.pkl"
    save_hazard_rate_model(bundle, pkl)
    return FillProbabilityPipeline.from_model_path(pkl)


def test_compute_metrics_and_comparison() -> None:
    m = compute_metrics(fills=10, total=100, realized=0.05, principal=1.0)
    assert m["fill_rate"] == pytest.approx(0.1)
    assert m["realized_return"] == pytest.approx(0.05)

    g = evaluate_strategy(H=5, strategy="game", fills=20, total=100, realized=0.1, principal=1.0)
    n = evaluate_strategy(H=5, strategy="naive", fills=15, total=100, realized=0.08, principal=1.0)
    q = evaluate_strategy(H=5, strategy="quantile", fills=18, total=100, realized=0.09, principal=1.0)
    c = compare_strategies(g, n, q)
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


def test_baselines_future_perturbation_zero_leakage() -> None:
    """Future perturbation test: mutating trade_date > mid MUST NOT alter recommendations at mid."""
    df = _make_panel_df(n_days=80, n_symbols=2)
    dates = sorted(df["trade_date"].unique().tolist())
    mid = dates[40]

    # Case 1: Normal window with trades.
    df_perturbed = df.copy()
    future_mask = df_perturbed["trade_date"] > mid
    df_perturbed.loc[future_mask, "vwap_rate"] = 999.0
    df_perturbed.loc[future_mask, "total_shares"] = 1_000_000

    naive = HistoricalMeanBaseline(lookback_days=20)
    quant = FixedQuantileBaseline(lookback_days=20, quantile=0.5)

    for sym in ("SYM0", "SYM1"):
        assert naive.recommend(df, mid, H=5, symbol=sym) == pytest.approx(
            naive.recommend(df_perturbed, mid, H=5, symbol=sym), abs=1e-12
        )
        assert quant.recommend(df, mid, H=5, symbol=sym) == pytest.approx(
            quant.recommend(df_perturbed, mid, H=5, symbol=sym), abs=1e-12
        )

    # Case 2: Fallback path when recent window has ZERO trades (must NOT touch future rows!).
    df_empty_win = df.copy()
    win_dates = set(dates[21:41])
    df_empty_win.loc[df_empty_win["trade_date"].isin(win_dates), "total_shares"] = 0
    df_empty_win.loc[df_empty_win["trade_date"].isin(win_dates), "vwap_rate"] = np.nan

    df_empty_perturbed = df_empty_win.copy()
    df_empty_perturbed.loc[df_empty_perturbed["trade_date"] > mid, "vwap_rate"] = 999.0
    df_empty_perturbed.loc[df_empty_perturbed["trade_date"] > mid, "total_shares"] = 1_000_000

    for sym in ("SYM0", "SYM1"):
        r_n1 = naive.recommend(df_empty_win, mid, H=5, symbol=sym)
        r_n2 = naive.recommend(df_empty_perturbed, mid, H=5, symbol=sym)
        assert r_n1 == pytest.approx(r_n2, abs=1e-12)
        assert r_n1 < 20.0  # came from past history, not 999.0!

        r_q1 = quant.recommend(df_empty_win, mid, H=5, symbol=sym)
        r_q2 = quant.recommend(df_empty_perturbed, mid, H=5, symbol=sym)
        assert r_q1 == pytest.approx(r_q2, abs=1e-12)
        assert r_q1 < 20.0


def test_fixed_quantile_baseline_missing_date_no_index_error() -> None:
    """Missing current_date (e.g. weekend/holiday) must not raise IndexError."""
    df = _make_panel_df(n_days=40, n_symbols=1)
    quant = FixedQuantileBaseline(lookback_days=20, quantile=0.5)
    # 2023-02-04 is a Saturday (not in bdate_range).
    r = quant.recommend(df, "2023-02-04", H=5, symbol="SYM0")
    assert 0.0 <= r <= 20.0


def test_per_symbol_isolation_in_baselines() -> None:
    """Mutating SYM1 rates must NOT change SYM0 recommendations."""
    df = _make_panel_df(n_days=60, n_symbols=2)
    dates = sorted(df["trade_date"].unique().tolist())
    df_mod = df.copy()
    df_mod.loc[df_mod["symbol"] == "SYM1", "vwap_rate"] = 19.5

    b1 = build_panel_baseline_rates(df, dates[-10:], H=5)
    b2 = build_panel_baseline_rates(df_mod, dates[-10:], H=5)
    for d in dates[-10:]:
        assert b1[("SYM0", d)]["naive"] == pytest.approx(b2[("SYM0", d)]["naive"], abs=1e-12)
        assert b1[("SYM0", d)]["quantile"] == pytest.approx(b2[("SYM0", d)]["quantile"], abs=1e-12)
        assert b1[("SYM0", d)]["naive"] < 3.0  # SYM0 stays ~2%, isolated from SYM1=19.5%


def test_run_backtest_per_fold_retraining_and_unit_principal(tmp_path: Path) -> None:
    """Strict Walk-Forward backtest with per-fold retraining and unit-principal realized return."""
    df = _make_panel_df(n_days=100, n_symbols=2, with_features=True)
    splits_path = _make_splits(tmp_path, sorted(df["trade_date"].unique().tolist()))

    result_set = run_backtest(
        df=df,
        splits_path=splits_path,
        horizons=(1, 5),
        retrain_per_fold=True,
        feature_columns=["f0", "f1", "f2"],
        export_csv=tmp_path / "backtest_results.csv",
    )
    assert set(result_set.results_by_H.keys()) == {1, 5}
    csv_path = tmp_path / "backtest_results.csv"
    assert csv_path.exists()
    df_out = pd.read_csv(csv_path)
    assert set(df_out["strategy"].unique()) == {"game", "naive", "quantile"}
    for _, row in df_out.iterrows():
        assert 0.0 <= row["fill_rate"] <= 1.0
        # Unit-principal realized return must be bounded by [0, 20.0] and <= fill_rate * 20.0.
        assert 0.0 <= row["realized_return"] <= 20.0 * row["fill_rate"] + 1e-9


def test_run_backtest_smoke_without_targets(tmp_path: Path) -> None:
    """Fallback smoke test when df lacks precomputed target_* columns."""
    df = _make_panel_df(n_days=100, n_symbols=2, with_features=False)
    splits_path = _make_splits(tmp_path, sorted(df["trade_date"].unique().tolist()))
    pipeline = _make_pipeline(tmp_path)
    result_set = run_backtest(
        df=df,
        pipeline=pipeline,
        splits_path=splits_path,
        horizons=(1, 5),
        retrain_per_fold=False,
        export_csv=tmp_path / "backtest_results.csv",
    )
    assert set(result_set.results_by_H.keys()) == {1, 5}
    assert (tmp_path / "backtest_results.csv").exists()


def test_optimize_r_in_backtest_context(tmp_path: Path) -> None:
    from game.expected_return import ExpectedReturnModel, OpportunityCostModel

    pipeline = _make_pipeline(tmp_path)
    model = ExpectedReturnModel(pipeline, cost_model=OpportunityCostModel())
    for h in HORIZONS:
        opt = optimize_r(model, h)
        assert 0.01 <= opt.r_star <= 20.0


def test_run_backtest_excludes_pre_train_start_warmup_rows(tmp_path: Path) -> None:
    """Fix #1: Pre-SBL warmup rows (< fold.train_start) must not contaminate per-fold training."""
    from sbl_calc.splits.walk_forward import WalkForwardFold, save_walk_forward_splits

    df = _make_panel_df(n_days=130, n_symbols=2, with_features=True)
    dates = sorted(df["trade_date"].unique().tolist())

    # Active SBL starts at dates[30]; dates[0..29] are pre-SBL warmup rows.
    fold = WalkForwardFold(
        fold_id=0,
        mode="expanding",
        train_start=dates[30],
        train_end=dates[89],
        embargo_start=dates[90],
        embargo_end=dates[109],
        val_start=dates[110],
        val_end=dates[129],
        embargo_days=20,
        train_days=60,
        val_days=20,
    )
    splits_path = tmp_path / "splits.json"
    save_walk_forward_splits([fold], splits_path)

    df_clean = df[df["trade_date"] >= fold.train_start].copy()
    df_polluted = df.copy()
    pre_mask = df_polluted["trade_date"] < fold.train_start
    df_polluted.loc[pre_mask, "f0"] = -500.0
    df_polluted.loc[pre_mask, "f1"] = 500.0
    df_polluted.loc[pre_mask, "target_has_fill_1"] = 0.0
    df_polluted.loc[pre_mask, "target_max_rate_1"] = np.nan
    df_polluted.loc[pre_mask, "target_has_fill_5"] = 0.0
    df_polluted.loc[pre_mask, "target_max_rate_5"] = np.nan

    res_clean = run_backtest(
        df=df_clean,
        splits_path=splits_path,
        horizons=(1, 5),
        retrain_per_fold=True,
        feature_columns=["f0", "f1", "f2"],
    )
    res_polluted = run_backtest(
        df=df_polluted,
        splits_path=splits_path,
        horizons=(1, 5),
        retrain_per_fold=True,
        feature_columns=["f0", "f1", "f2"],
    )

    for c_clean, c_pol in zip(res_clean.comparisons, res_polluted.comparisons):
        assert c_pol.game_strategy.fill_rate == pytest.approx(
            c_clean.game_strategy.fill_rate, abs=1e-12
        )
        assert c_pol.game_strategy.realized_return == pytest.approx(
            c_clean.game_strategy.realized_return, abs=1e-12
        )
