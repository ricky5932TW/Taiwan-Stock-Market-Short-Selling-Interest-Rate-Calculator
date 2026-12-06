"""Cross-horizon math & visualization tests (EVAL-02).

Covers:
- Survival term structure + monotonicity
- Pareto frontier + strategy tags
- Information decay
- Cross-horizon violation rates
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.math_derivations import (
    hazard_to_fill_probability,
    survival_term_structure,
    expected_return,
    pareto_frontier_points,
    cross_horizon_violation_rate,
)
from eval.term_structure import survival_curve, verify_monotonicity
from eval.pareto_frontier import compute as pareto_compute, tag_strategies
from eval.information_decay import weight_migration, decay_trend
from eval.cross_horizon_violation import violation_rate, write_csv
from eval.plots_cross_horizon import (
    term_structure_plot,
    pareto_plot,
    information_decay_plot,
    violation_comparison_plot,
)


def test_term_structure_and_pareto(tmp_path):
    """Survival term structure is monotone; Pareto frontier has points per horizon."""
    # Synthetic hazard rates per horizon/rate.
    hazard_rates = {
        1: {0.01: 0.005, 0.05: 0.02, 0.10: 0.03, 0.20: 0.05},
        3: {0.01: 0.004, 0.05: 0.015, 0.10: 0.025, 0.20: 0.04},
        5: {0.01: 0.003, 0.05: 0.012, 0.10: 0.02, 0.20: 0.035},
        20: {0.01: 0.002, 0.05: 0.01, 0.10: 0.015, 0.20: 0.03},
    }
    fill_prob = hazard_to_fill_probability(hazard_rates)
    assert set(fill_prob.keys()) == {1, 3, 5, 20}

    survival = survival_term_structure(fill_prob)
    for H in (1, 3, 5, 20):
        assert set(survival[H].keys()) == {0.01, 0.05, 0.10, 0.20}

    # Survival must be <= fill complement.
    for H in fill_prob:
        for r in fill_prob[H]:
            assert abs(survival[H][r] + fill_prob[H][r] - 1.0) < 1e-9

    # Build survival DataFrame and verify monotonicity.
    rates = [0.01, 0.05, 0.10, 0.20]
    surv_df = survival_curve(fill_prob, rates)
    assert surv_df.shape == (len(rates), 5)  # rate + 4 horizon cols
    mono = verify_monotonicity(surv_df)
    assert mono["monotone_all"] is True
    assert mono["n_rates"] == len(rates)

    # Pareto frontier.
    frontiers = pareto_frontier_points(fill_prob, rates, annual_rate=0.05)
    for H in (1, 3, 5, 20):
        assert H in frontiers
        assert len(frontiers[H]) >= 1
        for pt in frontiers[H]:
            assert "rate" in pt and "fill_rate" in pt and "expected_return" in pt

    # Expected return formula aligned with Phase 3 (expected_loan_days=20.0).
    er = expected_return(5.0, 5, 0.5, annual_rate=2.0, expected_loan_days=20.0)
    assert er == pytest.approx(0.5 * 5.0 - 0.5 * 2.0 * (5.0 / 20.0))

    # Plot output.
    plot_path = tmp_path / "term_structure.png"
    term_structure_plot(surv_df, plot_path)
    assert plot_path.exists() and plot_path.stat().st_size > 0

    # Strategy tagging: normalized [0, 1] balanced point and Phase-3-aligned ordering.
    synthetic_frontier = {
        5: [
            {"horizon": 5, "rate": 1.0, "fill_rate": 0.90, "expected_return": 0.85},
            {"horizon": 5, "rate": 3.0, "fill_rate": 0.85, "expected_return": 2.48},
            {"horizon": 5, "rate": 6.0, "fill_rate": 0.78, "expected_return": 4.57},
            {"horizon": 5, "rate": 10.0, "fill_rate": 0.60, "expected_return": 5.80},
        ]
    }
    syn_tagged = tag_strategies(synthetic_frontier)[5]
    assert syn_tagged["conservative"]["rate"] <= syn_tagged["balanced"]["rate"] <= syn_tagged["aggressive"]["rate"]
    assert syn_tagged["conservative"]["fill_rate"] >= syn_tagged["balanced"]["fill_rate"] >= syn_tagged["aggressive"]["fill_rate"]
    assert syn_tagged["balanced"]["rate"] != syn_tagged["aggressive"]["rate"]

    tagged = tag_strategies(frontiers)
    pareto_path = tmp_path / "pareto.png"
    pareto_plot(frontiers, tagged, pareto_path)
    assert pareto_path.exists() and pareto_path.stat().st_size > 0


def test_information_decay_and_violation(tmp_path):
    """Information decay trends and cross-horizon violation metrics."""
    # Synthetic attribution weights by horizon.
    attr_by_h = {
        1: {"feat_a": 0.8, "feat_b": 0.4, "feat_c": 0.2},
        3: {"feat_a": 0.6, "feat_b": 0.3, "feat_c": 0.15},
        5: {"feat_a": 0.45, "feat_b": 0.2, "feat_c": 0.1},
        20: {"feat_a": 0.2, "feat_b": 0.1, "feat_c": 0.05},
    }
    mig_df = weight_migration(attr_by_h)
    assert mig_df.shape == (3, 5)  # 3 features + rate + 4 horizon cols
    assert list(mig_df.columns) == ["feature", "H1", "H3", "H5", "H20"]

    decay = decay_trend(mig_df)
    assert decay["n_features"] == 3
    assert decay["n_decaying"] == 3  # all weights decay with horizon
    for trend in decay["trends"]:
        assert trend["decaying"] is True
        assert trend["slope"] < 0

    # Information decay plot.
    mig_path = tmp_path / "info_decay.png"
    information_decay_plot(mig_df, decay, mig_path)
    assert mig_path.exists() and mig_path.stat().st_size > 0

    # Cross-horizon violation.
    quantile_preds = {}
    y_true = {}
    rng = np.random.default_rng(0)
    n = 100
    for H in (1, 3, 5, 20):
        # Monotone quantile predictions mostly, with some crossing.
        q = np.column_stack(
            [
                rng.normal(1.0, 0.1, n),
                rng.normal(1.5, 0.1, n),
                rng.normal(2.0, 0.1, n),
                rng.normal(2.5, 0.1, n),
                rng.normal(3.0, 0.1, n),
            ]
        )
        quantile_preds[H] = pd.DataFrame(q, columns=[0.1, 0.25, 0.5, 0.75, 0.9])
        y_true[H] = pd.Series(rng.normal(2.0, 0.5, n))

    violation = violation_rate(quantile_preds, y_true)
    assert "per_horizon_crossing" in violation
    assert "cross_horizon_conflicts" in violation
    assert "mean_crossing_rate" in violation
    assert "mean_conflict_rate" in violation
    assert "overall_violation_rate" in violation
    assert set(violation["cross_horizon_conflicts"].keys()) == {"H1_vs_H3", "H3_vs_H5", "H5_vs_H20"}
    assert 0.0 <= violation["overall_violation_rate"] <= 1.0

    # Verify non-median quantile conflict (q=0.1 only) is detected.
    q_h1 = pd.DataFrame(np.tile([2.0, 2.5, 3.0, 3.5, 4.0], (10, 1)), columns=[0.1, 0.25, 0.5, 0.75, 0.9])
    q_h3 = pd.DataFrame(np.tile([1.5, 2.5, 3.0, 3.5, 4.0], (10, 1)), columns=[0.1, 0.25, 0.5, 0.75, 0.9])
    v_non_med = violation_rate({1: q_h1, 3: q_h3})
    assert v_non_med["cross_horizon_conflicts"]["H1_vs_H3"] == pytest.approx(1.0)

    # Violation plot.
    viol_path = tmp_path / "violation.png"
    violation_comparison_plot(violation, viol_path)
    assert viol_path.exists() and viol_path.stat().st_size > 0

    # CSV output with consistent metric naming.
    csv_path = tmp_path / "cross_horizon.csv"
    written = write_csv(violation, csv_path)
    assert written.exists()
    csv_df = pd.read_csv(csv_path)
    assert "metric" in csv_df.columns and "value" in csv_df.columns
    assert "H1_vs_H3_conflict_rate" in set(csv_df["metric"])
    assert "mean_conflict_rate" in set(csv_df["metric"])
