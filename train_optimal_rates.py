"""Train and export Phase 3 GAME-02 expected-return optimization on real data.

Loads models/hazard_rate_model.pkl (GAME-01), computes annualized-equivalent
E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * c(H) on the
training median feature vector (`feature_medians`), solves r*(H) for
H ∈ {1, 3, 5, 20}, builds conservative/balanced/aggressive quantile strategies,
and exports models/optimal_rates.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from game.expected_return import (
    DEFAULT_EXPECTED_LOAN_DAYS,
    ExpectedReturnModel,
    OpportunityCostModel,
)
from game.fill_probability import FillProbabilityPipeline
from game.optimizer import optimize_all_horizons
from game.quantile_strategy import build_all_horizons_strategies


MODEL_PATH = Path("models/hazard_rate_model.pkl")
OUT_PATH = Path("models/optimal_rates.json")


def main() -> None:
    pipeline = FillProbabilityPipeline.from_model_path(MODEL_PATH)
    cost_model = OpportunityCostModel(
        annual_rate_pct=2.0, expected_loan_days=DEFAULT_EXPECTED_LOAN_DAYS
    )
    # features=None defaults to the bundle's real training feature_medians.
    model = ExpectedReturnModel(pipeline, cost_model=cost_model)

    optimal_by_h = optimize_all_horizons(model)
    strategies_by_h = build_all_horizons_strategies(model)

    out: dict[str, object] = {}
    for h in (1, 3, 5, 20):
        opt = optimal_by_h[h]
        out[str(h)] = {
            "optimal_rate": {
                "r_star": round(float(opt.r_star), 4),
                "expected_return_max": round(float(opt.expected_return_max), 6),
            },
            "strategies": {
                name: {
                    "quantile": s.quantile,
                    "r_recommended": round(float(s.r_recommended), 4),
                    "expected_fill_rate": round(float(s.expected_fill_rate), 6),
                    "expected_return": round(float(s.expected_return), 6),
                }
                for name, s in strategies_by_h[h].items()
            },
        }
        print(
            f"H={h}: r*={opt.r_star:.4f}% ER_max={opt.expected_return_max:.6f} | "
            + ", ".join(
                f"{name}={s.r_recommended:.4f}% (fill={s.expected_fill_rate:.4f}, ER={s.expected_return:.4f})"
                for name, s in strategies_by_h[h].items()
            )
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Exported optimal rates to {OUT_PATH}")


if __name__ == "__main__":
    main()
