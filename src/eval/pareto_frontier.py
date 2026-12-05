"""Fill-rate × expected-return Pareto frontier (EVAL-02).

Scans r over [r_min, r_max] per horizon H using Phase 3's
E[return(r, H)] = r * P(fill | r, H) - c(H), builds Pareto frontiers, and
tags conservative / balanced / aggressive strategy points.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .math_derivations import pareto_frontier_points, expected_return

__all__ = [
    "compute",
    "tag_strategies",
]


def compute(
    fill_probabilities: dict[int, dict[float, float]],
    rates: list[float],
    annual_rate: float = 0.0,
) -> dict[int, list[dict[str, float]]]:
    """Build Pareto frontier points per horizon H.

    Returns dict[H] -> list of {horizon, rate, fill_rate, expected_return}.
    """
    return pareto_frontier_points(fill_probabilities, rates, annual_rate=annual_rate)


def tag_strategies(
    frontier_points: dict[int, list[dict[str, float]]],
) -> dict[int, dict[str, dict[str, float] | None]]:
    """Tag conservative / balanced / aggressive points on each horizon's frontier.

    For each horizon:
    * Conservative: lowest rate point (lowest fill, lowest opportunity cost).
    * Aggressive: highest expected-return point.
    * Balanced: point closest to the frontier's midpoint in (fill_rate, er) space.
    """
    tagged: dict[int, dict[str, dict[str, float] | None]] = {}
    for H, pts in frontier_points.items():
        if not pts:
            tagged[H] = {"conservative": None, "balanced": None, "aggressive": None}
            continue
        conservative = min(pts, key=lambda p: p["rate"])
        aggressive = max(pts, key=lambda p: p["expected_return"])
        # Balanced = min Euclidean distance to the ideal (max fill, max er).
        max_fill = max(p["fill_rate"] for p in pts)
        max_er = max(p["expected_return"] for p in pts)
        balanced = min(
            pts,
            key=lambda p: (p["fill_rate"] - max_fill) ** 2 + (p["expected_return"] - max_er) ** 2,
        )
        tagged[H] = {
            "conservative": conservative,
            "balanced": balanced,
            "aggressive": aggressive,
        }
    return tagged
