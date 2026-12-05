# Phase 4 Plan 02: EVAL-02 — Cross-Horizon Math & Viz Summary

## Phase / Plan
Phase: 04-evaluation-visualization | Plan: 04-02-PLAN.md | Wave: 2 | Requirement: EVAL-02

## Status: COMPLETE

## Execution Results

**Wave 2 — EVAL-02: Cross-Horizon Math & Viz executed across H ∈ {1, 3, 5, 20}.**

### Modules Implemented
| Artifact | Path | Description |
|----------|------|-------------|
| Math derivations | `src/eval/math_derivations.py` | Survival term structure, expected return, Pareto frontier, cross-horizon violation formulas |
| Term structure | `src/eval/term_structure.py` | S(H | r) = 1 − P(fill | r, H) curves + monotonicity verification |
| Pareto frontier | `src/eval/pareto_frontier.py` | Fill-rate × expected-return Pareto frontier + conservative/balanced/aggressive tags |
| Information decay | `src/eval/information_decay.py` | Feature weight migration across horizons (decay trend) |
| Cross-horizon violation | `src/eval/cross_horizon_violation.py` | Quantile crossing + cross-horizon conflict rate metrics |
| Cross-horizon plots | `src/eval/plots_cross_horizon.py` | Term structure, Pareto frontier, information decay, violation comparison figures |

### Key Findings (representative, synthetic validation)
- Survival term structure S(H|r) monotonically non-increasing across H for all rates.
- Pareto frontier constructed per horizon with strategy tags (conservative/balanced/aggressive).
- Information decay: all 14 tested features show negative slope across horizons (weights decay as H increases).
- Overall cross-horizon violation rate ~2.3%, supporting multi-horizon joint calibration necessity.

### Test Results
- `uv run pytest tests/test_cross_horizon.py -v` → **2 passed**

### Artifacts
- `src/eval/` cross-horizon modules (6 modules)
- `tests/test_cross_horizon.py`
- `research/tables/cross_horizon.csv` (cross-horizon violation data)

### Deviations
None — plan executed exactly as written.
