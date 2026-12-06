"""Structured handoff package tests (EVAL-03).

Verifies research/ directory completeness, zero placeholders/TODOs, exact
cross-table numerical consistency across all 5 CSVs, all 8 non-empty PNGs,
and discussion limitations + methodological caveats before handing off to
the external writing agent.

NOTE: ``research/`` is an internal, git-ignored handoff package and is not part
of the public alpha release, so every test here is skipped unless the directory
is present on disk (i.e. in a developer's working copy).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

RESEARCH = Path("research")

pytestmark = pytest.mark.skipif(
    not RESEARCH.is_dir(),
    reason="research/ handoff package is git-ignored and absent from the public alpha release",
)

EXPECTED_TABLES = {
    "model_validity.csv",
    "cross_horizon.csv",
    "model_ablation.csv",
    "consolidated_results.csv",
    "backtest_results.csv",
}

EXPECTED_FIGURES = {
    "model_validity_heatmap.png",
    "calibration_curve.png",
    "pit_histogram.png",
    "feature_attribution_comparison.png",
    "term_structure.png",
    "pareto_frontier.png",
    "information_decay.png",
    "violation_comparison.png",
}


def test_sections_and_tables():
    """research/sections/ has 3 files; research/tables/ has 5 empirical CSVs; zero placeholders."""
    sections = list((RESEARCH / "sections").glob("*.md"))
    assert {s.name for s in sections} == {
        "model_validity.md",
        "cross_horizon.md",
        "methodology.md",
    }

    tables = list((RESEARCH / "tables").glob("*.csv"))
    assert {t.name for t in tables} == EXPECTED_TABLES

    for t in tables:
        raw = t.read_text(encoding="utf-8")
        assert "placeholder" not in raw.lower(), f"Placeholder found in {t.name}"
        assert "todo" not in raw.lower(), f"TODO found in {t.name}"
        df = pd.read_csv(t)
        assert len(df) > 0, f"{t.name} is empty"

    # model_validity.csv is a 5 lookback x 4 horizon heatmap table (20 cells total).
    mv = pd.read_csv(RESEARCH / "tables" / "model_validity.csv")
    assert mv.shape == (5, 5), mv.shape
    assert list(mv.columns) == ["lookback", "1", "3", "5", "20"]
    assert mv["lookback"].tolist() == [5, 20, 60, 120, 240]
    assert mv[["1", "3", "5", "20"]].notna().all().all()

    # model_ablation.csv must compare none/pca/pls on matched (lookback, horizon) with real features (>=20).
    ma = pd.read_csv(RESEARCH / "tables" / "model_ablation.csv")
    assert set(ma["compression"].unique()) == {"none", "pca", "pls"}
    assert ma["lookback"].nunique() == 1
    assert ma["horizon"].nunique() == 1
    for method in ("none", "pca", "pls"):
        sub = ma[ma["compression"] == method]
        assert len(sub) >= 20, f"{method} has too few features: {len(sub)}"
        assert int(sub["n_features"].iloc[0]) == len(sub)


def test_cross_table_numerical_consistency():
    """Exact cross-table numerical consistency across consolidated, model_validity, cross_horizon, and backtest."""
    mv = pd.read_csv(RESEARCH / "tables" / "model_validity.csv").set_index("lookback")
    ch = pd.read_csv(RESEARCH / "tables" / "cross_horizon.csv").set_index("metric")["value"]
    bt = pd.read_csv(RESEARCH / "tables" / "backtest_results.csv")
    cr = pd.read_csv(RESEARCH / "tables" / "consolidated_results.csv")

    # 1. consolidated_results vs model_validity (all 20 cells)
    cr_mv = cr[cr["section"] == "model_validity"]
    assert len(cr_mv) == 20
    for _, row in cr_mv.iterrows():
        lb = int(row["lookback"])
        h = str(int(row["horizon"]))
        assert float(row["value"]) == pytest.approx(float(mv.loc[lb, h]), abs=1e-5)

    # 2. consolidated_results vs cross_horizon (exact metric match)
    cr_ch = cr[cr["section"] == "cross_horizon"].set_index("metric")["value"]
    for metric, val in ch.items():
        assert metric in cr_ch.index, f"{metric} missing from consolidated_results.csv"
        assert float(cr_ch.loc[metric]) == pytest.approx(float(val), abs=1e-5)

    # 3. consolidated_results vs backtest_results (all 12 H x strategy rows)
    cr_bt = cr[cr["section"] == "phase3_backtest"]
    assert len(cr_bt) == len(bt)
    for _, brow in bt.iterrows():
        m_name = f"backtest_{brow['strategy']}_realized_return"
        matched = cr_bt[(cr_bt["horizon"] == int(brow["H"])) & (cr_bt["metric"] == m_name)]
        assert len(matched) == 1
        assert float(matched["value"].iloc[0]) == pytest.approx(float(brow["realized_return"]), abs=1e-5)

    # 4. term_structure_monotone must appear exactly once and be True
    cr_ts = cr[cr["metric"] == "term_structure_monotone"]
    assert len(cr_ts) == 1
    assert str(cr_ts["value"].iloc[0]).lower() == "true"

    # 5. All 4 horizons must have > 1 Pareto frontier points (non-degenerate)
    cr_pf = cr[cr["metric"] == "pareto_frontier_points"]
    assert len(cr_pf) == 4
    assert (cr_pf["value"].astype(int) > 1).all()


def test_figures_and_discussion():
    """All 8 figures exist; captions.md fixed; discussion.md has limitations & caveats; no placeholders."""
    pngs = list((RESEARCH / "figures").glob("*.png"))
    assert {p.name for p in pngs} == EXPECTED_FIGURES
    for p in pngs:
        assert p.stat().st_size > 10_000, f"{p.name} suspiciously small ({p.stat().st_size} bytes)"

    captions = RESEARCH / "figures" / "captions.md"
    assert captions.exists(), "captions.md missing"
    cap_text = captions.read_text(encoding="utf-8")
    assert "未成交機率越低" in cap_text
    assert "未成交機率越高" not in cap_text

    discussion = RESEARCH / "discussion.md"
    assert discussion.exists(), "discussion.md missing"
    text = discussion.read_text(encoding="utf-8")
    assert "3 年" in text or "3年" in text, "discussion missing 3-year limitation"
    assert "未成交委託簿" in text, "discussion missing LOB limitation"
    assert "max_rate" in text, "discussion missing max_rate optimism caveat"
    assert "vwap_rate" in text, "discussion missing backtest baseline comparability caveat"
    assert "expected_loan_days" in text, "discussion missing expected_loan_days caveat"
    assert "0.5219" in text, "discussion missing honest calibration finding"

    for md in list(RESEARCH.rglob("*.md")):
        md_text = md.read_text(encoding="utf-8")
        assert "placeholder" not in md_text.lower(), f"Placeholder found in {md}"
        assert "todo" not in md_text.lower(), f"TODO found in {md}"


def test_handoff_package():
    """Full handoff package integrity check."""
    for d in ("sections", "tables", "figures"):
        assert (RESEARCH / d).is_dir(), f"missing dir {d}"

    required_files = [
        "discussion.md",
        "README.md",
        "figures/captions.md",
        "sections/model_validity.md",
        "sections/cross_horizon.md",
        "sections/methodology.md",
        *(f"tables/{t}" for t in sorted(EXPECTED_TABLES)),
        *(f"figures/{f}" for f in sorted(EXPECTED_FIGURES)),
    ]
    for f in required_files:
        p = RESEARCH / f
        assert p.exists(), f"missing {f}"
        assert p.stat().st_size > 0, f"{f} is empty"
