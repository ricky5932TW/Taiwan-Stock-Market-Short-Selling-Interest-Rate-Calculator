"""回測評估指標與對比報告 (Evaluation) — GAME-03.

計算成交率（fill rate）與實現利息（realized return），並產出策略對比
報告：博弈最佳化 vs 歷史均價 vs 固定分位。支援輸出 CSV 數據表供 Phase 4
消費。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class BacktestResult:
    """單一策略在單一 H 上的回測結果。

    Fields
    ------
    H : int
        等待窗口（天）。
    strategy : str
        "game" / "naive" / "quantile"。
    fill_rate : float
        成交率 = 實際成交次數 / 總掛單次數 ∈ [0, 1]。
    realized_return : float
        實現利息 = Σ(成交費率 × 成交股數) / 總出借股數（百分比單位）。
    n_trades : int
        總掛單次數。
    n_fills : int
        實際成交次數。
    """

    H: int
    strategy: str
    fill_rate: float
    realized_return: float
    n_trades: int
    n_fills: int


@dataclass(slots=True)
class StrategyComparison:
    """單一 H 上的策略對比。

    Fields
    ------
    H : int
    game_strategy : BacktestResult
    baseline_naive : BacktestResult
    baseline_quantile : BacktestResult
    fill_rate_diff_game_vs_naive : float
    fill_rate_diff_game_vs_quantile : float
    return_diff_game_vs_naive : float
    return_diff_game_vs_quantile : float
    """

    H: int
    game_strategy: BacktestResult
    baseline_naive: BacktestResult
    baseline_quantile: BacktestResult

    @property
    def fill_rate_diff_game_vs_naive(self) -> float:
        return self.game_strategy.fill_rate - self.baseline_naive.fill_rate

    @property
    def fill_rate_diff_game_vs_quantile(self) -> float:
        return self.game_strategy.fill_rate - self.baseline_quantile.fill_rate

    @property
    def return_diff_game_vs_naive(self) -> float:
        return self.game_strategy.realized_return - self.baseline_naive.realized_return

    @property
    def return_diff_game_vs_quantile(self) -> float:
        return self.game_strategy.realized_return - self.baseline_quantile.realized_return


def compute_metrics(
    *,
    fills: int,
    total: int,
    realized: float,
    principal: float,
) -> dict[str, float]:
    """計算單一策略的成交率與實現利息。

    fill_rate = fills / total ∈ [0, 1]
    realized_return = realized / principal（百分比單位）
    """
    fill_rate = float(fills) / float(total) if total > 0 else 0.0
    fill_rate = float(np.clip(fill_rate, 0.0, 1.0))
    realized_return = float(realized) / float(principal) if principal > 0 else 0.0
    return {"fill_rate": fill_rate, "realized_return": realized_return}


def evaluate_strategy(
    *,
    H: int,
    strategy: str,
    fills: int,
    total: int,
    realized: float,
    principal: float,
) -> BacktestResult:
    """建構單一 BacktestResult。"""
    m = compute_metrics(fills=fills, total=total, realized=realized, principal=principal)
    return BacktestResult(
        H=int(H),
        strategy=strategy,
        fill_rate=m["fill_rate"],
        realized_return=m["realized_return"],
        n_trades=int(total),
        n_fills=int(fills),
    )


def compare_strategies(
    game: BacktestResult,
    naive: BacktestResult,
    quantile: BacktestResult,
) -> StrategyComparison:
    """建構 StrategyComparison（三策略必須為同一 H）。"""
    if not (game.H == naive.H == quantile.H):
        raise ValueError(
            f"H mismatch: game={game.H}, naive={naive.H}, quantile={quantile.H}"
        )
    return StrategyComparison(
        H=game.H,
        game_strategy=game,
        baseline_naive=naive,
        baseline_quantile=quantile,
    )


def export_results(
    comparisons: list[StrategyComparison],
    path: Path | str,
) -> Path:
    """將回測結果匯出為 CSV 數據表（供 Phase 4 EVAL-03 交接包消費）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for c in comparisons:
        rows.append(
            {
                "H": c.H,
                "strategy": "game",
                "fill_rate": c.game_strategy.fill_rate,
                "realized_return": c.game_strategy.realized_return,
                "n_trades": c.game_strategy.n_trades,
                "n_fills": c.game_strategy.n_fills,
            }
        )
        rows.append(
            {
                "H": c.H,
                "strategy": "naive",
                "fill_rate": c.baseline_naive.fill_rate,
                "realized_return": c.baseline_naive.realized_return,
                "n_trades": c.baseline_naive.n_trades,
                "n_fills": c.baseline_naive.n_fills,
            }
        )
        rows.append(
            {
                "H": c.H,
                "strategy": "quantile",
                "fill_rate": c.baseline_quantile.fill_rate,
                "realized_return": c.baseline_quantile.realized_return,
                "n_trades": c.baseline_quantile.n_trades,
                "n_fills": c.baseline_quantile.n_fills,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(target, index=False, encoding="utf-8-sig")
    return target


__all__ = [
    "BacktestResult",
    "StrategyComparison",
    "compute_metrics",
    "evaluate_strategy",
    "compare_strategies",
    "export_results",
]
