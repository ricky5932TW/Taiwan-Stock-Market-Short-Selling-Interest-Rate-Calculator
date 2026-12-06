"""Naive baselines for Phase 2 model-validity comparison (MODL-01, EVAL-01).

These provide the reference pinball losses that the trained models must beat:

* ``naive_persistence``: predict the last observed causal rate matching the target
  definition (``last_valid_max_rate`` for ``target_max_rate_*``, ``last_valid_vwap_rate``
  for ``target_vwap_rate_*``).
* ``rolling_historical_quantile``: predict a trailing empirical quantile of each
  symbol's own strictly causal past rates (shifted by the horizon ``H`` to prevent
  multi-horizon lookahead).
* ``target_shuffling``: null reference scoring predictions against a shuffled
  validation target, destroying any real feature-target pairing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbl_calc.modeling.metrics import multi_horizon_pinball_loss


def _train_target_median(
    train_df: pd.DataFrame | None,
    target_col: str,
    fill_col: str,
) -> float:
    """Compute a strictly causal fallback median from ``train_df`` only."""
    if train_df is None or train_df.empty:
        return 0.0
    if target_col not in train_df.columns or fill_col not in train_df.columns:
        return 0.0
    vals = pd.to_numeric(train_df[target_col], errors="coerce").to_numpy(dtype=float)
    mask = (train_df[fill_col].to_numpy() == 1.0) & np.isfinite(vals)
    if not np.any(mask):
        return 0.0
    return float(np.median(vals[mask]))


def _infer_horizon(target_col: str, horizon: int | None) -> int:
    """Infer positive integer horizon H from ``horizon`` or ``target_col`` suffix."""
    if horizon is not None:
        return max(1, int(horizon))
    tail = target_col.rsplit("_", 1)[-1]
    if tail.isdigit():
        return max(1, int(tail))
    return 1


def naive_persistence_pinball(
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
    train_df: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Pinball loss of the last-valid-rate persistence baseline on one horizon."""
    mask = (val_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        val_df[target_col].to_numpy(dtype=float)
    )
    if mask.sum() == 0:
        return {"pinball_mean": float("nan")}
    y = val_df[target_col].to_numpy(dtype=float)[mask]

    if target_col.startswith("target_max_rate") and "last_valid_max_rate" in val_df.columns:
        rate_col = "last_valid_max_rate"
    elif "last_valid_vwap_rate" in val_df.columns:
        rate_col = "last_valid_vwap_rate"
    elif "last_valid_max_rate" in val_df.columns:
        rate_col = "last_valid_max_rate"
    else:
        rate_col = None

    if rate_col is not None:
        pred = pd.to_numeric(val_df[rate_col], errors="coerce").to_numpy(dtype=float)[mask]
    else:
        pred = np.full_like(y, np.nan)

    # Fall back to strictly causal train median where persistence is undefined.
    finite = np.isfinite(pred)
    if not np.all(finite):
        fill = _train_target_median(train_df, target_col, fill_col)
        pred = np.where(finite, pred, fill)
    return multi_horizon_pinball_loss(y, pred, quantiles)


def rolling_historical_quantile_pinball(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantile: float = 0.5,
    window: int = 60,
    horizon: int | None = None,
) -> dict[str, float]:
    """Pinball loss of a trailing per-symbol empirical-quantile baseline.

    The quantile is computed from each symbol's own strictly causal history:
    ``target_col`` (whose window covers ``t+1..t+H``) is shifted by ``H`` rows
    so row ``t`` only observes completed outcomes ending on or before ``t``.
    """
    shift_steps = _infer_horizon(target_col, horizon)
    combined = (
        pd.concat(
            [
                train_df[["trade_date", "symbol", target_col, fill_col]],
                val_df[["trade_date", "symbol", target_col, fill_col]],
            ],
            ignore_index=True,
        )
        .sort_values(["symbol", "trade_date"], kind="mergesort")
        .reset_index(drop=True)
    )

    preds = np.full(len(combined), np.nan, dtype=float)
    for _, grp in combined.groupby("symbol", sort=False):
        rates = pd.to_numeric(grp[target_col], errors="coerce")
        # Strictly causal trailing quantile: shift by horizon H to prevent multi-horizon lookahead.
        q = rates.shift(shift_steps).rolling(window=window, min_periods=5).quantile(quantile)
        preds[grp.index.to_numpy()] = q.to_numpy(dtype=float)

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
        fill = _train_target_median(train_df, target_col, fill_col)
        pred = np.where(finite, pred, fill)
    return multi_horizon_pinball_loss(y, pred, (quantile,))


def target_shuffling_pinball(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    fill_col: str,
    quantiles: tuple[float, ...] = (0.5,),
    seed: int = 20250101,
    y_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """No-skill reference: score ``y_pred`` (or train-mean fallback) vs shuffled val target.

    Passing a non-constant ``y_pred`` breaks the permutation-invariance of a constant-mean
    baseline and directly measures loss when feature-target pairing is destroyed.
    """
    mask_tr = (train_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        train_df[target_col].to_numpy(dtype=float)
    )
    mask_va = (val_df[fill_col].to_numpy() == 1.0) & np.isfinite(
        val_df[target_col].to_numpy(dtype=float)
    )
    if mask_tr.sum() == 0 or mask_va.sum() == 0:
        return {"pinball_mean": float("nan")}
    y = val_df[target_col].to_numpy(dtype=float)[mask_va]
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y)
    if y_pred is not None:
        pred = np.asarray(y_pred, dtype=float)
        if pred.shape != y.shape:
            raise ValueError(
                f"y_pred shape {pred.shape} does not match masked validation target shape {y.shape}"
            )
    else:
        train_mean = float(np.mean(train_df[target_col].to_numpy(dtype=float)[mask_tr]))
        pred = np.full_like(y, train_mean)
    return multi_horizon_pinball_loss(y_shuffled, pred, quantiles)