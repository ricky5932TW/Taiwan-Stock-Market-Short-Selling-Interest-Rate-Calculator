"""Naive baselines for Phase 2 model-validity comparison (MODL-01, EVAL-01).

These provide the reference pinball losses that the trained models must beat:

* ``naive_persistence``: predict the last observed causal rate (``last_valid_vwap_rate``).
* ``rolling_historical_quantile``: predict a trailing empirical quantile of each
  symbol's own past rates (expanding, strictly causal via shift).
* ``target_shuffling``: a null model that predicts the TRAIN target mean but is scored
  against a shuffled validation target, destroying any real signal; its pinball loss is
  the "no-skill" reference the real model should improve upon.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.modeling.metrics import multi_horizon_pinball_loss


def naive_persistence_pinball(
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
) -> dict[str, float]:
    """Pinball loss of the last-valid-rate persistence baseline on one horizon."""
    mask = (val_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        val_df[target_col].to_numpy(dtype=float)
    )
    if mask.sum() == 0:
        return {"pinball_mean": float("nan")}
    y = val_df[target_col].to_numpy(dtype=float)[mask]
    if "last_valid_vwap_rate" in val_df.columns:
        pred = pd.to_numeric(val_df["last_valid_vwap_rate"], errors="coerce").to_numpy(dtype=float)[
            mask
        ]
    else:
        pred = np.full_like(y, np.nan)
    # Fall back to train median where persistence is undefined.
    finite = np.isfinite(pred)
    if not np.all(finite):
        fill = np.nanmedian(y) if np.any(np.isfinite(y)) else 0.0
        pred = np.where(finite, pred, fill)
    return multi_horizon_pinball_loss(y, pred, quantiles)


def rolling_historical_quantile_pinball(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantile: float = 0.5,
    window: int = 60,
) -> dict[str, float]:
    """Pinball loss of a trailing per-symbol empirical-quantile baseline.

    The quantile is computed from each symbol's own causal history (the union of the
    fold-train tail and the validation rows strictly before t), so it never sees the
    future. Implemented via an expanding ``groupby('symbol')`` rolling quantile.
    """
    combined = pd.concat(
        [
            train_df[["trade_date", "symbol", target_col, fill_col]],
            val_df[["trade_date", "symbol", target_col, fill_col]],
        ],
        ignore_index=True,
    ).sort_values(["symbol", "trade_date"], kind="mergesort")

    preds = np.full(len(combined), np.nan, dtype=float)
    for _, grp in combined.groupby("symbol", sort=False):
        rates = pd.to_numeric(grp[target_col], errors="coerce")
        # Strictly causal trailing quantile (shift by 1 to exclude current row).
        q = rates.shift(1).rolling(window=window, min_periods=5).quantile(quantile)
        preds[grp.index.to_numpy()] = q.to_numpy(dtype=float)

    combined = combined.reset_index(drop=True)
    preds = preds[: len(combined)]
    val_mask = combined["trade_date"].isin(set(val_df["trade_date"])).to_numpy()
    fill_mask = (combined[fill_col].to_numpy() == 1.0) & np.isfinite(
        combined[target_col].to_numpy(dtype=float)
    )
    mask = val_mask & fill_mask
    if mask.sum() == 0:
        return {"pinball_mean": float("nan")}
    y = combined[target_col].to_numpy(dtype=float)[mask]
    pred = preds[mask]
    finite = np.isfinite(pred)
    if not np.all(finite):
        fill = np.nanmedian(y) if np.any(np.isfinite(y)) else 0.0
        pred = np.where(finite, pred, fill)
    return multi_horizon_pinball_loss(y, pred, (quantile,))


def target_shuffling_pinball(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
    seed: int = 20250101,
) -> dict[str, float]:
    """No-skill reference: train-mean prediction scored vs a shuffled val target."""
    mask_tr = (train_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        train_df[target_col].to_numpy(dtype=float)
    )
    mask_va = (val_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        val_df[target_col].to_numpy(dtype=float)
    )
    if mask_tr.sum() == 0 or mask_va.sum() == 0:
        return {"pinball_mean": float("nan")}
    train_mean = float(np.mean(train_df[target_col].to_numpy(dtype=float)[mask_tr]))
    y = val_df[target_col].to_numpy(dtype=float)[mask_va]
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y)
    pred = np.full_like(y, train_mean)
    return multi_horizon_pinball_loss(y_shuffled, pred, quantiles)