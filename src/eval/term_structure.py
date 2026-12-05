"""Survival probability term structure (EVAL-02).

Computes S(H | r) = 1 - P(fill | r, H) from Phase 3 fill probabilities,
produces term-structure curves at H in {1, 3, 5, 20}, and verifies monotonicity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .math_derivations import survival_term_structure

__all__ = [
    "survival_curve",
    "verify_monotonicity",
]


def survival_curve(
    fill_probabilities: dict[int, dict[float, float]],
    rates: list[float] | None = None,
) -> pd.DataFrame:
    """Build a DataFrame of S(H | r) = 1 - P(fill | r, H).

    Rows = rates, columns = horizons {1, 3, 5, 20}. Values in [0, 1].
    """
    survival = survival_term_structure(fill_probabilities)
    if rates is None:
        rates = sorted({r for rate_map in fill_probabilities.values() for r in rate_map})
    rows: list[dict[str, Any]] = []
    for r in rates:
        row: dict[str, Any] = {"rate": float(r)}
        for H in (1, 3, 5, 20):
            row[f"S_H{H}"] = float(survival.get(H, {}).get(r, float("nan")))
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def verify_monotonicity(
    survival_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5, 20),
) -> dict[str, Any]:
    """Verify S(H|r) is monotonically non-increasing in H for every rate.

    Returns per-rate pass/fail and an overall boolean.
    """
    cols = [f"S_H{h}" for h in horizons]
    per_rate: list[dict[str, Any]] = []
    all_pass = True
    for _, row in survival_df.iterrows():
        vals = [row[c] for c in cols]
        is_mono = all(
            vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1)
        ) and all(np.isfinite(v) for v in vals)
        per_rate.append(
            {
                "rate": float(row["rate"]),
                "monotone": bool(is_mono),
                "values": {f"H{h}": float(v) for h, v in zip(horizons, vals)},
            }
        )
        if not is_mono:
            all_pass = False
    return {
        "monotone_all": bool(all_pass),
        "per_rate": per_rate,
        "n_rates": len(per_rate),
    }
