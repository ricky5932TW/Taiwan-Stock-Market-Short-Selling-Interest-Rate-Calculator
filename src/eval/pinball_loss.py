"""Multi-Horizon Pinball Loss computation + improvement heatmap data (EVAL-01).

Computes Pinball loss per (lookback, horizon) cell for both candidate models
and baselines, then derives the relative improvement rate:

    improvement_rate = (baseline_pinball - model_pinball) / baseline_pinball

Positive values mean the model beats the baseline. The heatmap data table is
written to ``research/tables/model_validity.csv`` for EVAL-03 consumption.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.modeling.metrics import multi_horizon_pinball_loss

LOOKBACK_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 240)
HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
BASELINES: tuple[str, ...] = ("naive_persistence", "rolling_quantile", "target_shuffling")

__all__ = [
    "compute",
    "improvement_heatmap",
    "write_heatmap_csv",
]


def compute(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: tuple[float, ...] = (0.5,),
) -> dict[str, float]:
    """Mean pinball loss per quantile plus macro average across levels."""
    return multi_horizon_pinball_loss(y_true, y_pred, quantiles)


def improvement_rate(baseline_pinball: float, model_pinball: float) -> float:
    """Relative improvement rate = (baseline - model) / baseline.

    Positive = model better than baseline. Returns NaN when baseline is
    non-positive or non-finite (avoid division by zero / meaningless sign).
    """
    if not np.isfinite(baseline_pinball) or baseline_pinball <= 0:
        return float("nan")
    if not np.isfinite(model_pinball):
        return float("nan")
    return float((baseline_pinball - model_pinball) / baseline_pinball)


def improvement_heatmap(
    results: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build a Lookback x Horizon improvement-rate heatmap DataFrame.

    Each input row must carry ``lookback``, ``horizon``, ``model_pinball`` and
    at least one baseline pinball key (e.g. ``naive_pinball``). The output
    DataFrame is indexed by lookback (rows) with horizon columns (1,3,5,20),
    values = mean improvement rate across folds for each cell.
    """
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(index=LOOKBACK_WINDOWS, columns=HORIZONS, dtype=float)

    if {"model_pinball", "best_baseline_pinball"}.issubset(df.columns):
        agg = (
            df.groupby(["lookback", "horizon"])[["model_pinball", "best_baseline_pinball"]]
            .mean()
            .reset_index()
        )
        agg["improvement_rate"] = [
            improvement_rate(bp, mp)
            for bp, mp in zip(agg["best_baseline_pinball"], agg["model_pinball"])
        ]
        pivot = agg.pivot(index="lookback", columns="horizon", values="improvement_rate")
    else:
        pivot = (
            df.groupby(["lookback", "horizon"])["improvement_rate"]
            .mean()
            .reset_index()
            .pivot(index="lookback", columns="horizon", values="improvement_rate")
        )
    pivot = pivot.reindex(index=LOOKBACK_WINDOWS, columns=HORIZONS)
    return pivot


def write_heatmap_csv(
    heatmap: pd.DataFrame,
    path: Path,
) -> Path:
    """Persist the Lookback x Horizon improvement-rate heatmap to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    heatmap.to_csv(path)
    return path
