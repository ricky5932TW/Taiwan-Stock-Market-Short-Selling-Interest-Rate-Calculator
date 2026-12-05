"""Walk-Forward 回測主入口 (Backtest) — GAME-03.

對 H ∈ {1, 3, 5, 20} 各獨立執行 Walk-Forward 回測，比較：
1. 博弈最佳化策略（r*(H) 來自 GAME-02 優化器，P(fill|r,H) 來自 GAME-01 風險函數）
2. 歷史均價基線
3. 固定分位基線

嚴格遵循 Phase 1 Walk-Forward 切分索引（embargo_days >= 20），避免未來資訊洩漏。
輸出成交率與實現利息，並匯出 research/tables/backtest_results.csv 供 Phase 4 消費。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from game.baselines import build_baseline_rates
from game.evaluation import (
    BacktestResult,
    compare_strategies,
    evaluate_strategy,
    export_results,
)
from game.fill_probability import FillProbabilityPipeline
from game.optimizer import optimize_r
from sbl_calc.splits.walk_forward import load_walk_forward_splits


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)


@dataclass(slots=True)
class BacktestConfig:
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    naive_lookback: int = 60
    quantile_lookback: int = 60
    quantile: float = 0.5


@dataclass(slots=True)
class BacktestResultSet:
    comparisons: list[Any] = field(default_factory=list)
    results_by_H: dict[int, list[BacktestResult]] = field(default_factory=dict)


def run_backtest(
    *,
    df: pd.DataFrame,
    pipeline: FillProbabilityPipeline,
    splits_path: Path | str,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    naive_lookback: int = 60,
    quantile_lookback: int = 60,
    quantile: float = 0.5,
    export_csv: Path | str | None = None,
) -> BacktestResultSet:
    """執行 Walk-Forward 回測，回傳所有 H 與策略的結果。

    對每個 fold：
      - 訓練期（train）：用於估計基線歷史統計（僅 ≤ train_end）。
      - 驗證期（val）：在每個 val 交易日 t，以 t 前的資訊決定掛單利率 r，
        則在 [t+1, t+H] 窗口內觀察是否成交（target_has_fill_H）與成交費率。
    """
    from sbl_calc.splits.walk_forward import WalkForwardFold

    folds = load_walk_forward_splits(Path(splits_path))
    comparisons: list[Any] = []
    results_by_H: dict[int, list[BacktestResult]] = {h: [] for h in horizons}

    feature_cols = pipeline.model_bundle.get("feature_columns", [])
    if feature_cols and feature_cols[0] == "rate":
        feature_cols = feature_cols[1:]

    # Expected feature dimension (excluding the rate column that is prepended
    # internally by compute_fill_probability).
    n_features = int(pipeline.model_bundle.get("n_features", 0))
    rate_prepended = bool(pipeline.model_bundle.get("rate_prepended", False))
    expected_feat_dim = n_features - 1 if rate_prepended else n_features

    for h in horizons:
        game_results: list[BacktestResult] = []
        naive_results: list[BacktestResult] = []
        quantile_results: list[BacktestResult] = []

        # 預先計算每個交易日的基線利率（在整個 df 上，僅用 ≤ t 資訊）。
        dates = sorted(df["trade_date"].dropna().unique().tolist())
        baseline_rates = build_baseline_rates(
            df,
            dates,
            h,
            naive_lookback=naive_lookback,
            quantile_lookback=quantile_lookback,
            quantile=quantile,
        )

        for fold in folds:
            # 基於 fold 的驗證期日期進行回測（僅使用 ≤ t 資訊）。
            val_dates = _dates_in_range(df, fold.val_start, fold.val_end)
            if not val_dates:
                continue

            game_fills = 0
            game_total = 0
            game_realized = 0.0
            game_principal = 0.0

            naive_fills = 0
            naive_total = 0
            naive_realized = 0.0
            naive_principal = 0.0

            quant_fills = 0
            quant_total = 0
            quant_realized = 0.0
            quant_principal = 0.0

            for val_date in val_dates:
                # 取 val_date 的最新特徵（≤ t），並 pad/truncate 至模型期望的
                # 特徵維度（不含 rate 欄，因 compute_fill_probability 會內部 prepend rate）。
                feat_row = _latest_features(df, val_date, feature_cols, expected_feat_dim)
                if feat_row is None:
                    continue
                X = np.asarray(feat_row, dtype=float).reshape(1, -1)

                # --- 博弈策略：r*(H) ---
                r_star = optimize_r(_model_from_pipeline(pipeline), h).r_star
                p_fill_game = float(
                    pipeline.predict(r=r_star, features=X, H=h).fill_probability
                )
                # 在 [t+1, t+H] 觀察實際成交。
                fill_game, rate_game, shares_game = _observe_fill(
                    df, val_date, h, r_star
                )
                game_total += 1
                game_fills += int(fill_game)
                if fill_game:
                    game_realized += float(rate_game) * float(shares_game)
                game_principal += float(shares_game) if shares_game else 1.0

                # --- 歷史均價基線 ---
                r_naive = float(baseline_rates[str(val_date)]["naive"])
                fill_naive, rate_naive, shares_naive = _observe_fill(
                    df, val_date, h, r_naive
                )
                naive_total += 1
                naive_fills += int(fill_naive)
                if fill_naive:
                    naive_realized += float(rate_naive) * float(shares_naive)
                naive_principal += float(shares_naive) if shares_naive else 1.0

                # --- 固定分位基線 ---
                r_quant = float(baseline_rates[str(val_date)]["quantile"])
                fill_quant, rate_quant, shares_quant = _observe_fill(
                    df, val_date, h, r_quant
                )
                quant_total += 1
                quant_fills += int(fill_quant)
                if fill_quant:
                    quant_realized += float(rate_quant) * float(shares_quant)
                quant_principal += float(shares_quant) if shares_quant else 1.0

            # 每個 fold 產出一個 BacktestResult（聚合該 fold 的所有 val 日）。
            game_results.append(
                evaluate_strategy(
                    H=h,
                    strategy="game",
                    fills=game_fills,
                    total=game_total,
                    realized=game_realized,
                    principal=game_principal if game_principal > 0 else 1.0,
                )
            )
            naive_results.append(
                evaluate_strategy(
                    H=h,
                    strategy="naive",
                    fills=naive_fills,
                    total=naive_total,
                    realized=naive_realized,
                    principal=naive_principal if naive_principal > 0 else 1.0,
                )
            )
            quantile_results.append(
                evaluate_strategy(
                    H=h,
                    strategy="quantile",
                    fills=quant_fills,
                    total=quant_total,
                    realized=quant_realized,
                    principal=quant_principal if quant_principal > 0 else 1.0,
                )
            )

        # 聚合所有 fold 的結果（簡單平均）。
        results_by_H[h] = game_results + naive_results + quantile_results
        comparisons.append(
            _aggregate_comparison(h, game_results, naive_results, quantile_results)
        )

    if export_csv is not None:
        export_results(comparisons, export_csv)

    return BacktestResultSet(comparisons=comparisons, results_by_H=results_by_H)


def _dates_in_range(df: pd.DataFrame, start: str, end: str) -> list[str]:
    mask = (df["trade_date"] >= start) & (df["trade_date"] <= end)
    return sorted(df.loc[mask, "trade_date"].dropna().unique().tolist())


def _latest_features(
    df: pd.DataFrame, date: str, feature_cols: list[str], expected_dim: int | None = None
) -> np.ndarray | None:
    """取 date 最新的一列特徵（≤ t），並 pad/truncate 至 expected_dim。"""
    sub = df[df["trade_date"] <= date]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if not feature_cols:
        arr = np.zeros(max(expected_dim or 1, 1), dtype=float)
        return arr
    vals = []
    for c in feature_cols:
        if c in df.columns:
            vals.append(pd.to_numeric(row[c], errors="coerce"))
        else:
            vals.append(np.nan)
    arr = np.array(vals, dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if expected_dim is not None:
        if arr.shape[0] < expected_dim:
            arr = np.pad(arr, (0, expected_dim - arr.shape[0]))
        elif arr.shape[0] > expected_dim:
            arr = arr[:expected_dim]
    return arr


def _model_from_pipeline(pipeline: FillProbabilityPipeline):
    """建構一個極簡的 ExpectedReturnModel 供 optimize_r 使用（僅依賴 rate）。

    此處不需要完整的 ExpectedReturnModel；只需 optimize_r 能呼叫
    expected_return(r, H)。我們用一個小型 wrapper。
    """
    from game.expected_return import ExpectedReturnModel, OpportunityCostModel

    return ExpectedReturnModel(pipeline, cost_model=OpportunityCostModel())


def _observe_fill(
    df: pd.DataFrame, trade_date: str, H: int, r: float
) -> tuple[int, float, float]:
    """在 [trade_date+1, trade_date+H] 觀察是否成交與成交費率/股數。

    回傳 (fill: 0/1, rate: 成交加權費率, shares: 成交股數)。
    嚴格使用未來窗口資訊（回測觀察期，非決策期）。
    """
    sub = df[df["trade_date"] > trade_date].sort_values(
        "trade_date", kind="mergesort"
    )
    # 取未來 H 個交易日。
    future_dates = sorted(sub["trade_date"].dropna().unique().tolist())[:H]
    if not future_dates:
        return 0, 0.0, 0.0

    win = df[df["trade_date"].isin(future_dates)]
    vwap = pd.to_numeric(win["vwap_rate"], errors="coerce")
    shares = pd.to_numeric(win["total_shares"], errors="coerce").fillna(0.0)
    max_rate = pd.to_numeric(win["max_rate"], errors="coerce")

    # 成交判定：窗口內最高費率 >= 掛單利率 r，且有成交股數。
    valid = (shares > 0) & max_rate.notna()
    if valid.sum() == 0:
        return 0, 0.0, 0.0

    # 若窗口內任何一天 max_rate >= r，視為成交（掛單被吃）。
    fill = int(bool((max_rate[valid] >= r).any()))

    if fill:
        # 成交加權費率：以 vwap_rate 加權，股數為權。
        w = shares[valid]
        rv = vwap[valid]
        valid2 = rv.notna() & (w > 0)
        if valid2.sum() > 0:
            rate = float((rv[valid2] * w[valid2]).sum() / w[valid2].sum())
            sh = float(w[valid2].sum())
        else:
            rate = float(max_rate[valid].mean())
            sh = float(w.sum())
    else:
        rate = 0.0
        sh = 0.0

    return fill, rate, sh


def _aggregate_comparison(
    H: int,
    game_results: list[BacktestResult],
    naive_results: list[BacktestResult],
    quantile_results: list[BacktestResult],
) -> Any:
    """將多個 fold 的結果聚合為單一 StrategyComparison（平均）。"""

    def avg(results: list[BacktestResult], attr: str) -> float:
        return float(np.mean([getattr(r, attr) for r in results])) if results else 0.0

    def total(results: list[BacktestResult], attr: str) -> int:
        return int(sum(getattr(r, attr) for r in results))

    game = BacktestResult(
        H=H,
        strategy="game",
        fill_rate=avg(game_results, "fill_rate"),
        realized_return=avg(game_results, "realized_return"),
        n_trades=total(game_results, "n_trades"),
        n_fills=total(game_results, "n_fills"),
    )
    naive = BacktestResult(
        H=H,
        strategy="naive",
        fill_rate=avg(naive_results, "fill_rate"),
        realized_return=avg(naive_results, "realized_return"),
        n_trades=total(naive_results, "n_trades"),
        n_fills=total(naive_results, "n_fills"),
    )
    quantile = BacktestResult(
        H=H,
        strategy="quantile",
        fill_rate=avg(quantile_results, "fill_rate"),
        realized_return=avg(quantile_results, "realized_return"),
        n_trades=total(quantile_results, "n_trades"),
        n_fills=total(quantile_results, "n_fills"),
    )
    return compare_strategies(game, naive, quantile)


__all__ = [
    "BacktestConfig",
    "BacktestResultSet",
    "run_backtest",
]
