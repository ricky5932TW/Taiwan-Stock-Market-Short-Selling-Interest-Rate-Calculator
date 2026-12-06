"""Fill-rate × expected-return Pareto frontier (EVAL-02).

Scans r over [r_min, r_max] per horizon H using Phase 3's
E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * annual_rate * (H / expected_loan_days),
builds non-dominated Pareto frontiers, and tags conservative / balanced / aggressive
strategy points aligned with Phase 3 ordering:
  - conservative: lower ask rate / higher fill rate
  - balanced: closest to utopia (1, 1) in [0, 1]-normalized (fill_rate, expected_return) space
  - aggressive: higher ask rate / lower fill rate (max expected return on the frontier)
"""

from __future__ import annotations

from .math_derivations import DEFAULT_EXPECTED_LOAN_DAYS, pareto_frontier_points

__all__ = [
    "compute",
    "tag_strategies",
]


def compute(
    fill_probabilities: dict[int, dict[float, float]],
    rates: list[float],
    annual_rate: float = 0.0,
    expected_loan_days: float = DEFAULT_EXPECTED_LOAN_DAYS,
) -> dict[int, list[dict[str, float]]]:
    """Build Pareto frontier points per horizon H.

    Returns dict[H] -> list of {horizon, rate, fill_rate, expected_return}.
    """
    return pareto_frontier_points(
        fill_probabilities,
        rates,
        annual_rate=annual_rate,
        expected_loan_days=expected_loan_days,
    )


def tag_strategies(
    frontier_points: dict[int, list[dict[str, float]]],
) -> dict[int, dict[str, dict[str, float] | None]]:
    """Tag conservative / balanced / aggressive points on each horizon's frontier.

    Aligned with Phase 3 strategy semantics:
    * Conservative: lowest ask rate on the frontier (highest fill rate).
    * Aggressive: highest ask rate on the frontier (highest expected return,
      lowest fill rate on the Pareto frontier).
    * Balanced: point minimizing Euclidean distance to utopia ``(1, 1)`` after
      min-max normalizing ``(fill_rate, expected_return)`` to ``[0, 1]``.
    """
    tagged: dict[int, dict[str, dict[str, float] | None]] = {}
    for H, pts in frontier_points.items():
        if not pts:
            tagged[H] = {"conservative": None, "balanced": None, "aggressive": None}
            continue
        conservative = min(pts, key=lambda p: p["rate"])
        aggressive = max(pts, key=lambda p: (p["rate"], p["expected_return"]))

        fills = [p["fill_rate"] for p in pts]
        ers = [p["expected_return"] for p in pts]
        min_fill, max_fill = min(fills), max(fills)
        min_er, max_er = min(ers), max(ers)
        fill_span = max_fill - min_fill
        er_span = max_er - min_er

        def _norm_dist_sq(p: dict[str, float]) -> float:
            nf = (p["fill_rate"] - min_fill) / fill_span if fill_span > 1e-12 else 1.0
            ne = (p["expected_return"] - min_er) / er_span if er_span > 1e-12 else 1.0
            return (nf - 1.0) ** 2 + (ne - 1.0) ** 2

        balanced = min(pts, key=_norm_dist_sq)
        tagged[H] = {
            "conservative": conservative,
            "balanced": balanced,
            "aggressive": aggressive,
        }
    return tagged
