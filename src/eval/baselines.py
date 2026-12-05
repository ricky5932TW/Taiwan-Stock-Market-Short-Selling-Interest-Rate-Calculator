"""Three Naive baselines for model-validity comparison (EVAL-01).

Provides reference Pinball losses that trained models must beat:

* ``naive_persistence``: predict the last observed causal rate.
* ``rolling_quantile``: predict a trailing empirical quantile of each symbol's
  own past rates (expanding, strictly causal via shift).
* ``target_shuffling``: null model predicting the train target mean scored
  against a shuffled validation target — the "no-skill" reference.

All three operate on the same (lookback, horizon) grid as the candidate model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.modeling.metrics import multi_horizon_pinball_loss
from sbl_calc.modeling.baselines import (
    naive_persistence_pinball as _naive_persistence_pinball,
    rolling_historical_quantile_pinball as _rolling_quantile_pinball,
    target_shuffling_pinball as _target_shuffling_pinball,
)

__all__ = [
    "naive_persistence",
    "rolling_quantile",
    "target_shuffling",
    "all_baselines",
]


def naive_persistence(
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
) -> dict[str, Any]:
    """Pinball loss of the last-valid-rate persistence baseline on one horizon."""
    res = _naive_persistence_pinball(val_df, target_col, fill_col, quantiles)
    return {
        "method": "naive_persistence",
        "pinball_mean": res["pinball_mean"],
        "per_quantile": {k: v for k, v in res.items() if k.startswith("pinball_q")},
    }


def rolling_quantile(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantile: float = 0.5,
    window: int = 60,
) -> dict[str, Any]:
    """Pinball loss of a trailing per-symbol empirical-quantile baseline."""
    res = _rolling_quantile_pinball(
        train_df, val_df, target_col, fill_col, quantile=quantile, window=window
    )
    return {
        "method": "rolling_quantile",
        "pinball_mean": res["pinball_mean"],
    }


def target_shuffling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
    seed: int = 20250101,
) -> dict[str, Any]:
    """No-skill reference: train-mean prediction scored vs a shuffled val target."""
    res = _target_shuffling_pinball(
        train_df, val_df, target_col, fill_col, quantiles=quantiles, seed=seed
    )
    return {
        "method": "target_shuffling",
        "pinball_mean": res["pinball_mean"],
        "per_quantile": {k: v for k, v in res.items() if k.startswith("pinball_q")},
    }


def all_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
    seed: int = 20250101,
) -> dict[str, dict[str, Any]]:
    """Run all three baselines on the same (train, val) split."""
    return {
        "naive_persistence": naive_persistence(val_df, target_col, fill_col, quantiles),
        "rolling_quantile": rolling_quantile(
            train_df, val_df, target_col, fill_col, quantile=quantiles[0]
        ),
        "target_shuffling": target_shuffling(
            train_df, val_df, target_col, fill_col, quantiles=quantiles, seed=seed
        ),
    }
