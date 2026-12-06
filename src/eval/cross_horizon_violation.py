"""Single / multi-horizon cross-horizon violation rate (EVAL-02).

Computes quantile inversion and cross-horizon conflict metrics from
Walk-Forward Out-of-Fold quantile predictions. Reuses math_derivations
for the core calculation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .math_derivations import cross_horizon_violation_rate

__all__ = [
    "violation_rate",
    "write_csv",
]


def violation_rate(
    quantile_preds: dict[int, pd.DataFrame],
    y_true: dict[int, pd.Series] | None = None,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Compute violation metrics across horizons.

    quantile_preds[H] = DataFrame of shape (n_rows, n_quantiles), columns in
    quantiles order.
    """
    qpred = {H: np.asarray(df, dtype=float) for H, df in quantile_preds.items()}
    return cross_horizon_violation_rate(qpred, y_true, quantiles=quantiles)


def write_csv(
    result: dict[str, Any],
    path: Path,
) -> Path:
    """Persist violation summary to CSV with consistent metric names."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for H, rate in result.get("per_horizon_crossing", {}).items():
        rows.append(
            {
                "metric": f"H{H}_quantile_crossing_rate",
                "value": float(rate),
            }
        )
    for pair, rate in result.get("cross_horizon_conflicts", {}).items():
        metric_name = f"{pair}_conflict_rate" if str(pair).startswith("H") else f"H{pair}_conflict_rate"
        rows.append(
            {
                "metric": metric_name,
                "value": float(rate),
            }
        )
    if "mean_crossing_rate" in result:
        rows.append(
            {
                "metric": "mean_crossing_rate",
                "value": float(result["mean_crossing_rate"]),
            }
        )
    if "mean_conflict_rate" in result:
        rows.append(
            {
                "metric": "mean_conflict_rate",
                "value": float(result["mean_conflict_rate"]),
            }
        )
    rows.append(
        {
            "metric": "overall_violation_rate",
            "value": float(result.get("overall_violation_rate", 0.0)),
        }
    )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
