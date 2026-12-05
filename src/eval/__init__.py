"""Phase 4 EVAL-01..03 evaluation & visualization package.

Modules:
- walkforward: strict Walk-Forward time splitting with embargo gap.
- baselines: Naive Persistence / Rolling Historical Quantile / Target Shuffling.
- model_validity: main model-validity evaluation entry point.
- pinball_loss: Multi-Horizon Pinball Loss + improvement heatmap data.
- calibration: Walk-Forward Out-of-Fold calibration curve + PIT histogram.
- feature_attribution: Permutation Importance / SHAP with compression before/after.
- plots: heatmap, calibration curve, PIT, feature-attribution comparison figures.
- term_structure: survival probability term structure from Phase 3 hazard function.
- pareto_frontier: fill-rate x expected-return Pareto frontier.
- information_decay: cross-horizon feature weight migration.
- cross_horizon_violation: single/multi-horizon quantile violation rate.
- math_derivations: cross-horizon relationship math derivations.
- plots_cross_horizon: cross-horizon relationship visualization.
"""

from __future__ import annotations

__all__ = [
    "walkforward",
    "baselines",
    "model_validity",
    "pinball_loss",
    "calibration",
    "feature_attribution",
    "plots",
    "term_structure",
    "pareto_frontier",
    "information_decay",
    "cross_horizon_violation",
    "math_derivations",
    "plots_cross_horizon",
]
