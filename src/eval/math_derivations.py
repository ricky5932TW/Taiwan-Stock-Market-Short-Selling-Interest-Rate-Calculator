"""Cross-horizon relationship math derivations (EVAL-02).

Pure mathematical derivations aligned with Phase 3 (``src/game/``):

* Survival probability term structure:
    S(H_k | r) = 1 - P(fill | r, H_k) = prod_{j=1}^{k} (1 - lambda_j(r))
    where lambda_j(r) = (P(H_j) - P(H_{j-1})) / (1 - P(H_{j-1})) is the
    discrete interval conditional hazard rate (matching ``src/game/hazard_rate.py``).
* Expected return objective (annualized equivalent, %/yr, matching ``src/game/expected_return.py``):
    E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H),
    where c(H) = annual_rate * (H / expected_loan_days), default expected_loan_days = 20.0.
* Pareto frontier: scan r over [r_min, r_max] per H, collect non-dominated
  (fill_rate, expected_return) points.
* Cross-horizon violation rate: quantile crossing (within each horizon) and
  cross-horizon conflict (across adjacent horizons for all quantiles).
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_EXPECTED_LOAN_DAYS: float = 20.0

__all__ = [
    "DEFAULT_EXPECTED_LOAN_DAYS",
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

    Under a constant daily hazard ``lambda`` over ``H`` days:
        P(fill | r, H) = 1 - (1 - lambda)^H.
    When working directly with Phase 3's ``hazard_rate_model.pkl``, prefer
    querying cumulative ``compute_fill_probabilities_grid`` directly, whose
    interval hazards satisfy ``S(H_k | r) = prod_{j=1}^{k} (1 - lambda_j(r))``.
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
    expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS,
) -> float:
    """Annualized expected return aligned with Phase 3 (``src/game/expected_return.py``):

        E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H)
        c(H) = annual_rate * (H / expected_loan_days)
    """
    if expected_loan_days <= 0:
        raise ValueError(f"expected_loan_days must be > 0, got {expected_loan_days}")
    c_h = float(annual_rate) * (float(H) / float(expected_loan_days))
    p = float(p_fill)
    return float(p * float(r) - (1.0 - p) * c_h)


def pareto_frontier_points(
    fill_probabilities: dict[int, dict[float, float]],
    rates: list[float],
    annual_rate: float = 0.0,
    expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS,
) -> dict[int, list[dict[str, float]]]:
    """Scan r over `rates` per horizon H and collect Pareto frontier points.

    For each H, a point (r, fill_rate, expected_return) is Pareto-optimal if no
    other point at the same H has both >= fill rate and >= expected return with
    at least one strict. Returns per-horizon frontier point lists sorted by rate.
    """
    frontiers: dict[int, list[dict[str, float]]] = {}
    for H, rate_map in fill_probabilities.items():
        points: list[dict[str, float]] = []
        for r in rates:
            if r not in rate_map:
                continue
            p_fill = rate_map[r]
            er = expected_return(
                r,
                H,
                p_fill,
                annual_rate=annual_rate,
                expected_loan_days=expected_loan_days,
            )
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
    y_true: dict[int, np.ndarray] | None = None,
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Measure single/multi-horizon quantile violation across ALL quantile levels.

    * Quantile inversion (crossing): at a given horizon, fraction of rows where
      predicted quantiles are not monotone non-decreasing across ``quantiles``.
    * Cross-horizon conflict: for adjacent horizon pairs ``(H1, H2)`` with
      ``H1 < H2``, fraction of aligned rows where ANY predicted quantile at
      ``H2`` is strictly less than the corresponding quantile at ``H1``
      (``q_H2 < q_H1 - 1e-9``), violating ``max_rate_{H2} >= max_rate_{H1}``.
    * Reports ``mean_crossing_rate`` and ``mean_conflict_rate`` separately as
      well as ``overall_violation_rate``.
    """
    del y_true  # Not needed for structural quantile/horizon consistency checks.
    horizons = sorted(quantile_preds.keys())
    results: dict[str, Any] = {
        "per_horizon_crossing": {},
        "cross_horizon_conflicts": {},
        "cross_horizon_conflicts_by_quantile": {},
        "mean_crossing_rate": 0.0,
        "mean_conflict_rate": 0.0,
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

    # Cross-horizon conflicts: adjacent horizon pairs across ALL quantile columns.
    conflict_rates: list[float] = []
    for i in range(len(horizons) - 1):
        H1, H2 = horizons[i], horizons[i + 1]
        pair_key = f"H{H1}_vs_H{H2}"
        q1 = np.asarray(quantile_preds[H1], dtype=float)
        q2 = np.asarray(quantile_preds[H2], dtype=float)
        if q1.ndim == 1:
            q1 = q1.reshape(-1, 1)
        if q2.ndim == 1:
            q2 = q2.reshape(-1, 1)
        n = min(len(q1), len(q2))
        n_cols = min(q1.shape[1], q2.shape[1])
        if n == 0 or n_cols == 0:
            results["cross_horizon_conflicts"][pair_key] = 0.0
            results["cross_horizon_conflicts_by_quantile"][pair_key] = {}
            conflict_rates.append(0.0)
            continue

        a1 = q1[:n, :n_cols]
        a2 = q2[:n, :n_cols]
        finite = np.all(np.isfinite(a1), axis=1) & np.all(np.isfinite(a2), axis=1)
        if np.any(finite):
            diff_mat = a2[finite] < (a1[finite] - 1e-9)
            any_conflict = np.any(diff_mat, axis=1)
            rate = float(np.mean(any_conflict))
            by_q = {
                f"q{int(round(quantiles[j] * 100)):02d}": float(np.mean(diff_mat[:, j]))
                for j in range(min(n_cols, len(quantiles)))
            }
        else:
            rate = 0.0
            by_q = {}
        results["cross_horizon_conflicts"][pair_key] = rate
        results["cross_horizon_conflicts_by_quantile"][pair_key] = by_q
        conflict_rates.append(rate)

    results["mean_crossing_rate"] = float(np.mean(crossing_rates)) if crossing_rates else 0.0
    results["mean_conflict_rate"] = float(np.mean(conflict_rates)) if conflict_rates else 0.0
    all_rates = crossing_rates + conflict_rates
    results["overall_violation_rate"] = float(np.mean(all_rates)) if all_rates else 0.0
    return results
