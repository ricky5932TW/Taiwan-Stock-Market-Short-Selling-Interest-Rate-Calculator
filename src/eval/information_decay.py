"""Cross-horizon feature weight migration / Information Decay (EVAL-02).

Computes how the same feature's attribution weight decays across horizons,
reusing Wave 1 feature-attribution results (Permutation Importance) computed
on Walk-Forward Out-of-Fold data. Output feeds the Information Decay plot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "weight_migration",
    "decay_trend",
]


def weight_migration(
    attribution_by_horizon: dict[int, dict[str, float]],
    horizons: tuple[int, ...] = (1, 3, 5, 20),
) -> pd.DataFrame:
    """Build a feature × horizon attribution matrix.

    attribution_by_horizon[H][feature] = importance weight at horizon H.
    Returns a DataFrame indexed by feature with horizon columns.
    """
    features: set[str] = set()
    for H in horizons:
        features.update(attribution_by_horizon.get(H, {}).keys())
    rows: list[dict[str, Any]] = []
    for feat in sorted(features):
        row: dict[str, Any] = {"feature": feat}
        for H in horizons:
            row[f"H{H}"] = float(attribution_by_horizon.get(H, {}).get(feat, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def decay_trend(
    migration_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5, 20),
) -> dict[str, Any]:
    """Compute per-feature decay trend across horizons.

    For each feature, fits a simple linear regression of weight vs horizon
    and reports slope (negative = decay) and R^2. Also reports the
    H1-to-H20 ratio.
    """
    cols = [f"H{h}" for h in horizons]
    trends: list[dict[str, Any]] = []
    for _, row in migration_df.iterrows():
        feat = row["feature"]
        vals = [row[c] for c in cols]
        if not any(np.isfinite(v) for v in vals):
            continue

        xs = np.asarray(horizons, dtype=float)
        ys = np.asarray(vals, dtype=float)
        mask = np.isfinite(ys)
        if mask.sum() < 2:
            continue
        slope, intercept = np.polyfit(xs[mask], ys[mask], 1)
        y_pred = slope * xs[mask] + intercept
        ss_res = float(np.sum((ys[mask] - y_pred) ** 2))
        ss_tot = float(np.sum((ys[mask] - np.mean(ys[mask])) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        h1 = float(ys[mask][0]) if mask.any() else 0.0
        h20 = float(ys[mask][-1]) if mask.any() else 0.0
        ratio = h20 / h1 if h1 != 0 else float("nan")
        trends.append(
            {
                "feature": feat,
                "slope": float(slope),
                "r2": float(r2),
                "h1_weight": h1,
                "h20_weight": h20,
                "h20_over_h1_ratio": ratio,
                "decaying": bool(slope < 0),
            }
        )
    trends.sort(key=lambda t: t["slope"])
    return {
        "trends": trends,
        "n_features": len(trends),
        "n_decaying": sum(1 for t in trends if t["decaying"]),
    }
