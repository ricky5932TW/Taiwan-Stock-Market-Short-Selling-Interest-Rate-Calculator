"""Walk-Forward 回測主入口 (Backtest) — GAME-03.

對 H ∈ {1, 3, 5, 20} 執行嚴格樣本外（Out-of-Sample）Walk-Forward 回測，比較：
1. 博弈最佳化策略（每 fold 僅以 fold.train_start <= trade_date <= fold.train_end 重訓風險函數，
   排除 pre-SBL warmup 區間並尊重 20 天 embargo，於 val_start..val_end 逐標的逐日以實測特徵求解 r*(H)）
2. 歷史均價基線（按 symbol 分組、嚴格因果 ≤ t）
3. 固定分位基線（按 symbol 分組、嚴格因果 ≤ t）

每筆 (symbol, trade_date) 掛單以單位本金（principal = 1.0）評估：
  - 成交條件：target_has_fill_H == 1 且 target_max_rate_H >= r（或於該 symbol
    未來 H 個交易日內 max_rate >= r）
  - 實現報酬：成交時為掛單利率 r（%/yr），未成交時為 0.0。
匯出 research/tables/backtest_results.csv 供 Phase 4 消費。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from game.baselines import FALLBACK_RATE_PCT, build_panel_baseline_rates
from game.evaluation import (
    BacktestResult,
    compare_strategies,
    evaluate_strategy,
    export_results,
)
from game.expected_return import (
    DEFAULT_EXPECTED_LOAN_DAYS,
    OpportunityCostModel,
    RATE_MAX_PCT,
    RATE_MIN_PCT,
)
from game.fill_probability import FillProbabilityPipeline
from game.hazard_rate import DEFAULT_RATE_GRID, train_hazard_rate_model
from game.monotonic_projection import enforce_monotonicity
from sbl_calc.splits.walk_forward import load_walk_forward_splits


DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 5, 20)


@dataclass(slots=True)
class BacktestConfig:
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    naive_lookback: int = 60
    quantile_lookback: int = 60
    quantile: float = 0.5
    annual_opp_rate_pct: float = 2.0
    expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS
    retrain_per_fold: bool = True
    max_train_rows: int | None = 6000
    n_rate_grid: int = 200


@dataclass(slots=True)
class BacktestResultSet:
    comparisons: list[Any] = field(default_factory=list)
    results_by_H: dict[int, list[BacktestResult]] = field(default_factory=dict)


def _has_precomputed_targets(df: pd.DataFrame, horizons: tuple[int, ...]) -> bool:
    for h in horizons:
        if (
            f"target_has_fill_{h}" not in df.columns
            or f"target_max_rate_{h}" not in df.columns
        ):
            return False
    return True


def _extract_feature_matrix(
    df_slice: pd.DataFrame,
    feature_cols: list[str],
    expected_dim: int | None = None,
) -> np.ndarray:
    """Extract numeric feature matrix (n_rows, n_feat) without the rate column."""
    n_rows = len(df_slice)
    if not feature_cols:
        return np.zeros((n_rows, max(expected_dim or 1, 1)), dtype=float)

    present = [c for c in feature_cols if c in df_slice.columns]
    if len(present) == len(feature_cols):
        X = (
            df_slice[feature_cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )
    else:
        cols_data = []
        for c in feature_cols:
            if c in df_slice.columns:
                cols_data.append(
                    pd.to_numeric(df_slice[c], errors="coerce").to_numpy(dtype=float)
                )
            else:
                cols_data.append(np.full(n_rows, np.nan, dtype=float))
        X = np.column_stack(cols_data) if cols_data else np.zeros((n_rows, 1), dtype=float)

    if expected_dim is not None:
        if X.shape[1] < expected_dim:
            pad = np.zeros((n_rows, expected_dim - X.shape[1]), dtype=float)
            X = np.hstack([X, pad])
        elif X.shape[1] > expected_dim:
            X = X[:, :expected_dim]
    return X


def _optimize_rates_batch(
    pipeline: FillProbabilityPipeline,
    X_val: np.ndarray,
    horizons: tuple[int, ...],
    cost_model: OpportunityCostModel,
    *,
    rate_min: float = RATE_MIN_PCT,
    rate_max: float = RATE_MAX_PCT,
    n_rate_grid: int = 200,
) -> dict[int, np.ndarray]:
    """Vectorized per-(symbol, date) r*(H) optimization across all rows in a fold.

    Returns dict {H: r_star_array of shape (n_rows,)}.
    """
    n_rows = X_val.shape[0]
    h_vals = sorted(int(h) for h in horizons)
    n_h = len(h_vals)
    if n_rows == 0:
        return {h: np.zeros(0, dtype=float) for h in h_vals}

    rate_grid = np.linspace(rate_min, rate_max, n_rate_grid)
    # Build (n_rows * n_rate_grid, 1 + n_feat) in one contiguous block.
    X_rep = np.repeat(X_val, n_rate_grid, axis=0)
    r_tile = np.tile(rate_grid, n_rows).reshape(-1, 1)
    X_full = np.hstack([r_tile, X_rep])

    # probs shape: (n_rows, n_rate_grid, n_h)
    probs = np.zeros((n_rows, n_rate_grid, n_h), dtype=float)
    for j, h in enumerate(h_vals):
        clf = pipeline.model_bundle["classifiers"][str(h)]
        p = np.clip(clf.predict_proba(X_full)[:, 1], 0.0, 1.0)
        probs[:, :, j] = p.reshape(n_rows, n_rate_grid)

    # Enforce monotonicity across H where any violation occurs.
    if n_h > 1:
        diffs = np.diff(probs, axis=2)
        viol_mask = np.any(diffs < -1e-12, axis=2)
        if viol_mask.any():
            if n_h == 4:
                # Exact vectorized L2 PAVA for K=4 (all 8 contiguous block partitions).
                v = probs[viol_mask]  # (M, 4)
                a, b, c, d = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
                ab = 0.5 * (a + b)
                bc = 0.5 * (b + c)
                cd = 0.5 * (c + d)
                abc = (a + b + c) / 3.0
                bcd = (b + c + d) / 3.0
                abcd = 0.25 * (a + b + c + d)
                cands = np.stack(
                    [
                        np.column_stack([ab, ab, c, d]),
                        np.column_stack([a, bc, bc, d]),
                        np.column_stack([a, b, cd, cd]),
                        np.column_stack([ab, ab, cd, cd]),
                        np.column_stack([abc, abc, abc, d]),
                        np.column_stack([a, bcd, bcd, bcd]),
                        np.column_stack([abcd, abcd, abcd, abcd]),
                    ],
                    axis=0,
                )  # (7, M, 4)
                is_mono = np.all(np.diff(cands, axis=2) >= -1e-12, axis=2)  # (7, M)
                sse = np.sum((cands - v[None, :, :]) ** 2, axis=2)  # (7, M)
                sse = np.where(is_mono, sse, np.inf)
                best_k = np.argmin(sse, axis=0)  # (M,)
                probs[viol_mask] = cands[best_k, np.arange(v.shape[0])]
            else:
                viol_rows, viol_rates = np.where(viol_mask)
                for i_row, i_rate in zip(viol_rows, viol_rates):
                    probs[i_row, i_rate, :] = enforce_monotonicity(
                        probs[i_row, i_rate, :], h_vals, mode="isotonic"
                    ).fixed_probs

    r_star_by_h: dict[int, np.ndarray] = {}
    for j, h in enumerate(h_vals):
        cost = float(cost_model(h))
        p_h = probs[:, :, j]  # (n_rows, n_rate_grid)
        er = p_h * rate_grid[None, :] - (1.0 - p_h) * cost
        best_idx = np.argmax(er, axis=1)
        r_star_by_h[h] = rate_grid[best_idx]

    return r_star_by_h


def _compute_symbol_future_targets(
    df: pd.DataFrame, horizons: tuple[int, ...]
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Fallback target computation per symbol when target_* columns are absent."""
    n = len(df)
    has_fill_out = {h: np.full(n, np.nan, dtype=float) for h in horizons}
    max_rate_out = {h: np.full(n, np.nan, dtype=float) for h in horizons}

    df_idx = df.copy()
    df_idx["_orig_pos"] = np.arange(n)
    groups = (
        df_idx.groupby("symbol", sort=False)
        if "symbol" in df_idx.columns
        else [("__DEFAULT__", df_idx)]
    )
    for _, grp in groups:
        g = grp.sort_values("trade_date", kind="mergesort")
        pos = g["_orig_pos"].to_numpy(dtype=int)
        mr = pd.to_numeric(g["max_rate"], errors="coerce").to_numpy(dtype=float)
        sh = (
            pd.to_numeric(g["total_shares"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        valid = (sh > 0.0) & np.isfinite(mr)
        m = len(g)
        for h in horizons:
            for i in range(m):
                end = i + h + 1
                if i + 1 >= m:
                    continue
                win_valid = valid[i + 1 : min(end, m)]
                if win_valid.any():
                    has_fill_out[h][pos[i]] = 1.0
                    max_rate_out[h][pos[i]] = float(
                        np.max(mr[i + 1 : min(end, m)][win_valid])
                    )
                else:
                    has_fill_out[h][pos[i]] = 0.0
                    max_rate_out[h][pos[i]] = np.nan

    return {h: (has_fill_out[h], max_rate_out[h]) for h in horizons}


def run_backtest(
    *,
    df: pd.DataFrame,
    pipeline: FillProbabilityPipeline | None = None,
    splits_path: Path | str,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    naive_lookback: int = 60,
    quantile_lookback: int = 60,
    quantile: float = 0.5,
    annual_opp_rate_pct: float = 2.0,
    expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS,
    retrain_per_fold: bool = True,
    max_train_rows: int | None = 6000,
    n_rate_grid: int = 200,
    feature_columns: list[str] | None = None,
    export_csv: Path | str | None = None,
) -> BacktestResultSet:
    """執行嚴格 Walk-Forward 樣本外回測，回傳所有 H 與策略的結果。

    對每個 fold：
      - 訓練期（fold.train_start <= trade_date <= fold.train_end）：重新訓練該 fold 的風險函數模型
        （排除 pre-SBL warmup 區間、尊重 20 天 embargo，絕不接觸 val 期資料）。
      - 驗證期（fold.val_start <= trade_date <= fold.val_end）：
        按 (symbol, trade_date) 逐筆評估：
          * 博弈策略：使用該標的當日實測特徵求解 r*(H)。
          * 歷史均價與固定分位基線：按 symbol 隔離、嚴格僅用 ≤ t 歷史資料。
          * 單位本金（principal = 1.0）實現報酬：成交得 r，未成交得 0。
    """
    folds = load_walk_forward_splits(Path(splits_path))
    h_tuple = tuple(sorted(int(h) for h in horizons))
    cost_model = OpportunityCostModel(
        annual_rate_pct=annual_opp_rate_pct,
        expected_loan_days=expected_loan_days,
    )

    # Determine feature columns.
    if feature_columns is not None:
        feat_cols = list(feature_columns)
    elif pipeline is not None:
        feat_cols = list(pipeline.model_bundle.get("feature_columns", []))
    else:
        from sbl_calc.features.builder import list_feature_columns

        feat_cols = list_feature_columns()
    if feat_cols and feat_cols[0] == "rate":
        feat_cols = feat_cols[1:]

    expected_feat_dim: int | None = None
    if pipeline is not None:
        n_f = int(pipeline.model_bundle.get("n_features", 0))
        rp = bool(pipeline.model_bundle.get("rate_prepended", False))
        expected_feat_dim = n_f - 1 if rp else n_f

    has_targets = _has_precomputed_targets(df, h_tuple)
    can_retrain = (
        retrain_per_fold
        and has_targets
        and len(feat_cols) > 0
        and all(c in df.columns for c in feat_cols)
    )
    if not can_retrain and pipeline is None:
        raise ValueError(
            "pipeline must be provided when retrain_per_fold=False or target/feature columns are missing"
        )

    work_df = df.copy()
    if "symbol" not in work_df.columns:
        work_df["symbol"] = "__DEFAULT__"
    work_df["trade_date"] = work_df["trade_date"].astype(str)
    work_df["symbol"] = work_df["symbol"].astype(str)

    if not has_targets:
        computed = _compute_symbol_future_targets(work_df, h_tuple)
        for h in h_tuple:
            work_df[f"target_has_fill_{h}"] = computed[h][0]
            work_df[f"target_max_rate_{h}"] = computed[h][1]

    # Precompute causal per-symbol baselines for all validation dates across folds.
    all_val_dates: set[str] = set()
    for fold in folds:
        mask = (work_df["trade_date"] >= fold.val_start) & (
            work_df["trade_date"] <= fold.val_end
        )
        all_val_dates.update(work_df.loc[mask, "trade_date"].unique().tolist())

    panel_baselines = build_panel_baseline_rates(
        work_df,
        sorted(all_val_dates),
        h_tuple[0],
        naive_lookback=naive_lookback,
        quantile_lookback=quantile_lookback,
        quantile=quantile,
    )

    game_results_by_h: dict[int, list[BacktestResult]] = {h: [] for h in h_tuple}
    naive_results_by_h: dict[int, list[BacktestResult]] = {h: [] for h in h_tuple}
    quant_results_by_h: dict[int, list[BacktestResult]] = {h: [] for h in h_tuple}

    for fold in folds:
        val_mask = (work_df["trade_date"] >= fold.val_start) & (
            work_df["trade_date"] <= fold.val_end
        )
        val_df = work_df.loc[val_mask].reset_index(drop=True)
        if val_df.empty:
            continue

        # --- Per-fold causal model retraining (fold.train_start <= trade_date <= fold.train_end) ---
        if can_retrain:
            train_df = work_df[
                (work_df["trade_date"] >= fold.train_start)
                & (work_df["trade_date"] <= fold.train_end)
            ]
            X_train = _extract_feature_matrix(train_df, feat_cols)
            y_dict = {
                h: pd.to_numeric(
                    train_df[f"target_has_fill_{h}"], errors="coerce"
                ).to_numpy(dtype=float)
                for h in h_tuple
            }
            max_rates_dict = {
                h: pd.to_numeric(
                    train_df[f"target_max_rate_{h}"], errors="coerce"
                ).to_numpy(dtype=float)
                for h in h_tuple
            }
            fold_bundle = train_hazard_rate_model(
                X_train,
                y_dict,
                horizons=h_tuple,
                base_model="logistic",
                max_rates_dict=max_rates_dict,
                rate_grid=DEFAULT_RATE_GRID,
                max_train_rows=max_train_rows,
                feature_columns=feat_cols,
                train_end=fold.train_end,
            )
            fold_pipeline = FillProbabilityPipeline(model_bundle=fold_bundle)
            fold_feat_dim: int | None = len(feat_cols)
        else:
            assert pipeline is not None
            fold_pipeline = pipeline
            fold_feat_dim = expected_feat_dim

        X_val = _extract_feature_matrix(val_df, feat_cols, expected_dim=fold_feat_dim)
        r_star_by_h = _optimize_rates_batch(
            fold_pipeline,
            X_val,
            h_tuple,
            cost_model,
            n_rate_grid=n_rate_grid,
        )

        # Align per-(symbol, date) baseline rates for val_df rows.
        val_syms = val_df["symbol"].to_numpy()
        val_dates = val_df["trade_date"].to_numpy()
        r_naive_arr = np.array(
            [
                panel_baselines.get((s, d), {}).get("naive", FALLBACK_RATE_PCT)
                for s, d in zip(val_syms, val_dates)
            ],
            dtype=float,
        )
        r_quant_arr = np.array(
            [
                panel_baselines.get((s, d), {}).get("quantile", FALLBACK_RATE_PCT)
                for s, d in zip(val_syms, val_dates)
            ],
            dtype=float,
        )

        for h in h_tuple:
            has_fill = pd.to_numeric(
                val_df[f"target_has_fill_{h}"], errors="coerce"
            ).to_numpy(dtype=float)
            max_rate = pd.to_numeric(
                val_df[f"target_max_rate_{h}"], errors="coerce"
            ).to_numpy(dtype=float)
            valid = np.isfinite(has_fill)
            n_orders = int(valid.sum())
            if n_orders == 0:
                continue

            hf_v = has_fill[valid] == 1.0
            mr_v = max_rate[valid]
            mr_finite = np.isfinite(mr_v)

            for strat_name, r_arr, bucket in (
                ("game", r_star_by_h[h][valid], game_results_by_h[h]),
                ("naive", r_naive_arr[valid], naive_results_by_h[h]),
                ("quantile", r_quant_arr[valid], quant_results_by_h[h]),
            ):
                filled = hf_v & mr_finite & (mr_v >= r_arr)
                n_fills = int(filled.sum())
                # Unit principal (1.0 per order): realized = ask rate r if filled else 0.
                realized_sum = float(np.where(filled, r_arr, 0.0).sum())
                bucket.append(
                    evaluate_strategy(
                        H=h,
                        strategy=strat_name,
                        fills=n_fills,
                        total=n_orders,
                        realized=realized_sum,
                        principal=float(n_orders),
                    )
                )

    comparisons: list[Any] = []
    results_by_H: dict[int, list[BacktestResult]] = {}
    for h in h_tuple:
        g_res = game_results_by_h[h]
        n_res = naive_results_by_h[h]
        q_res = quant_results_by_h[h]
        results_by_H[h] = g_res + n_res + q_res
        comparisons.append(_aggregate_comparison(h, g_res, n_res, q_res))

    if export_csv is not None:
        export_results(comparisons, export_csv)

    return BacktestResultSet(comparisons=comparisons, results_by_H=results_by_H)


def _aggregate_comparison(
    H: int,
    game_results: list[BacktestResult],
    naive_results: list[BacktestResult],
    quantile_results: list[BacktestResult],
) -> Any:
    """將多個 fold 的結果以交易筆數加權聚合為單一 StrategyComparison。"""

    def pool(results: list[BacktestResult], strategy: str) -> BacktestResult:
        total_trades = int(sum(r.n_trades for r in results))
        total_fills = int(sum(r.n_fills for r in results))
        if total_trades > 0:
            fill_rate = float(total_fills) / float(total_trades)
            realized_return = (
                float(sum(r.realized_return * r.n_trades for r in results))
                / float(total_trades)
            )
        else:
            fill_rate = 0.0
            realized_return = 0.0
        return BacktestResult(
            H=H,
            strategy=strategy,
            fill_rate=fill_rate,
            realized_return=realized_return,
            n_trades=total_trades,
            n_fills=total_fills,
        )

    return compare_strategies(
        pool(game_results, "game"),
        pool(naive_results, "naive"),
        pool(quantile_results, "quantile"),
    )


__all__ = [
    "BacktestConfig",
    "BacktestResultSet",
    "run_backtest",
]
