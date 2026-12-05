"""Cross-horizon relationship math derivations (EVAL-02).

Pure mathematical derivations connecting Phase 3 outputs:

* Survival probability term structure:
    S(H | r) = prod_{h=1}^{H} (1 - lambda(h | r)),  where lambda(h | r) = 1 - (1 - P(fill|r,h))^(1/h)
    equivalently S(H | r) = prod_{h=1}^{H} (1 - P(fill | r, h))  (if P is per-day conditional fill)
* Expected return objective:
    E[return(r, H)] = r * P(fill | r, H) - c(H),  c(H) = annual_rate * H / 252
* Pareto frontier: scan r over [r_min, r_max] per H, collect (fill_rate, expected_return) points.
* Cross-horizon violation rate: quantile crossing / period conflict counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "hazard_to_fill_probability",
    "survival_term_structure",
    "expected_return",
    "pareto_frontier_points",
    "cross_horizon_violation_rate",
]


def hazard_to_fill_probability(
    hazard_rates: dict[int, dict[float, float]],
) -> dict[int, dict[float, float]]:
    """Convert per-day hazard rates lambda(h|r) to cumulative P(fill | r, H).

    P(fill | r, H) = 1 - prod_{h=1}^{H} (1 - lambda(h | r)).
    Input: hazard_rates[H][r] = lambda(h|r) for h == H (per-day hazard at horizon H).
    Output: fill_prob[H][r] = P(fill | r, H).
    """
    fill_prob: dict[int, dict[float, float]] = {}
    for H, rate_map in hazard_rates.items():
        fill_prob[H] = {}
        for r, lam in rate_map.items():
            lam = float(lam)
            lam = min(max(lam, 0.0), 1.0)
            fill_prob[H][r] = 1.0 - (1.0 - lam) ** H
    return fill_prob


def survival_term_structure(
    fill_probabilities: dict[int, dict[float, float]],
) -> dict[int, dict[float, float]]:
    """Survival probability S(H | r) = 1 - P(fill | r, H).

    For each horizon H and rate r, S(H | r) = probability of NOT being filled
    within H days at rate r. Must be monotonically non-increasing in H.
    """
    survival: dict[int, dict[float, float]] = {}
    for H, rate_map in fill_probabilities.items():
        survival[H] = {}
        for r, p_fill in rate_map.items():
            survival[H][r] = float(1.0 - p_fill)
    return survival


def expected_return(
    r: float,
    H: int,
    p_fill: float,
    annual_rate: float = 0.0,
) -> float:
    """E[return(r, H)] = r * P(fill | r, H) - c(H), c(H) = annual_rate * H / 252."""
    c_h = annual_rate * H / 252.0
    return float(r * p_fill - c_h)


def pareto_frontier_points(
    fill_probabilities: dict[int, dict[float, float]],
    rates: list[float],
    annual_rate: float = 0.0,
) -> dict[int, list[dict[str, float]]]:
    """Scan r over `rates` per horizon H and collect Pareto frontier points.

    For each H, a point (r, fill_rate, expected_return) is Pareto-optimal if no
    other point at the same H has both >= fill rate and >= expected return with
    at least one strict. Returns per-horizon frontier point lists.
    """
    frontiers: dict[int, list[dict[str, float]]] = {}
    for H, rate_map in fill_probabilities.items():
        points: list[dict[str, float]] = []
        for r in rates:
            if r not in rate_map:
                continue
            p_fill = rate_map[r]
            er = expected_return(r, H, p_fill, annual_rate)
            points.append(
                {
                    "horizon": H,
                    "rate": float(r),
                    "fill_rate": float(p_fill),
                    "expected_return": float(er),
                }
            )
        # Pareto filter: keep non-dominated points.
        frontier: list[dict[str, float]] = []
        for p in points:
            dominated = False
            for q in points:
                if q is p:
                    continue
                if (
                    q["fill_rate"] >= p["fill_rate"]
                    and q["expected_return"] >= p["expected_return"]
                    and (q["fill_rate"] > p["fill_rate"] or q["expected_return"] > p["expected_return"])
                ):
                    dominated = True
                    break
            if not dominated:
                frontier.append(p)
        frontier.sort(key=lambda x: x["rate"])
        frontiers[H] = frontier
    return frontiers


def cross_horizon_violation_rate(
    quantile_preds: dict[int, np.ndarray],
    y_true: dict[int, np.ndarray],
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Measure single/multi-horizon quantile violation.

    * Quantile inversion (crossing): at a given horizon, fraction of rows where
      predicted quantiles are not monotone non-decreasing.
    * Cross-horizon conflict: for a pair (H1, H2) with H1 < H2, fraction of
      overlapping rows where the predicted quantile at H2 < quantile at H1
      (shorter horizon predicting a higher rate than longer horizon — a
      term-structure inversion that signals model inconsistency).
    """
    horizons = sorted(quantile_preds.keys())
    results: dict[str, Any] = {
        "per_horizon_crossing": {},
        "cross_horizon_conflicts": {},
        "overall_violation_rate": 0.0,
    }

    crossing_rates: list[float] = []
    for H in horizons:
        qpred = np.asarray(quantile_preds[H], dtype=float)
        if qpred.ndim == 1:
            qpred = qpred.reshape(-1, 1)
        if qpred.shape[1] < 2:
            results["per_horizon_crossing"][str(H)] = 0.0
            crossing_rates.append(0.0)
            continue
        finite = np.all(np.isfinite(qpred), axis=1)
        qf = qpred[finite]
        if len(qf) == 0:
            results["per_horizon_crossing"][str(H)] = 0.0
            crossing_rates.append(0.0)
            continue
        diffs = np.diff(qf, axis=1)
        crossing = np.any(diffs < -1e-9, axis=1)
        rate = float(np.mean(crossing))
        results["per_horizon_crossing"][str(H)] = rate
        crossing_rates.append(rate)

    # Cross-horizon conflicts: adjacent horizon pairs.
    conflict_rates: list[float] = []
    for i in range(len(horizons) - 1):
        H1, H2 = horizons[i], horizons[i + 1]
        q1 = np.asarray(quantile_preds[H1], dtype=float)
        q2 = np.asarray(quantile_preds[H2], dtype=float)
        n = min(len(q1), len(q2))
        if n == 0:
            results["cross_horizon_conflicts"][f"{H1}_vs_{H2}"] = 0.0
            conflict_rates.append(0.0)
            continue
        # Compare median (index of 0.5) predictions.
        med_idx = list(quantiles).index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        m1 = q1[:n, med_idx] if q1.ndim == 2 else q1[:n]
        m2 = q2[:n, med_idx] if q2.ndim == 2 else q2[:n]
        finite = np.isfinite(m1) & np.isfinite(m2)
        if np.any(finite):
            conflict = m2[finite] < m1[finite]  # longer horizon < shorter horizon
            rate = float(np.mean(conflict))
        else:
            rate = 0.0
        results["cross_horizon_conflicts"][f"{H1}_vs_{H2}"] = rate
        conflict_rates.append(rate)

    all_rates = crossing_rates + conflict_rates
    results["overall_violation_rate"] = float(np.mean(all_rates)) if all_rates else 0.0
    return results
