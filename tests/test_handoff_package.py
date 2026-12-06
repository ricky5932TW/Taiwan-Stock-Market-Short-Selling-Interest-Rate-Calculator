"""Structured handoff package tests (EVAL-03).

Verifies research/ directory completeness, data consistency, and discussion
limitations before handing off to the external writing agent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

RESEARCH = Path("research")


def test_sections_and_tables():
    """research/sections/ has 3 files; research/tables/ has 4 files; data from EVAL-01/EVAL-02."""
    sections = list((RESEARCH / "sections").glob("*.md"))
    assert len(sections) == 3, [s.name for s in sections]
    names = {s.name for s in sections}
    assert names == {
        "model_validity.md",
        "cross_horizon.md",
        "methodology.md",
    }

    tables = list((RESEARCH / "tables").glob("*.csv"))
    assert len(tables) == 4, [t.name for t in tables]
    tnames = {t.name for t in tables}
    assert tnames == {
        "model_validity.csv",
        "cross_horizon.csv",
        "model_ablation.csv",
        "consolidated_results.csv",
    }

    # All tables readable and non-empty.
    for t in tables:
        df = pd.read_csv(t)
        assert len(df) > 0, f"{t.name} is empty"

    # model_validity.csv is a 5 lookback x 4 horizon heatmap table (20 cells total).
    mv = pd.read_csv(RESEARCH / "tables" / "model_validity.csv")
    assert mv.shape == (5, 5), mv.shape
    assert list(mv.columns) == ["lookback", "1", "3", "5", "20"]
    assert mv["lookback"].tolist() == [5, 20, 60, 120, 240]
    assert mv[["1", "3", "5", "20"]].notna().all().all()

    # consolidated_results.csv aggregates all key metrics.
    cr = pd.read_csv(RESEARCH / "tables" / "consolidated_results.csv")
    assert len(cr) > 0


def test_figures_and_discussion():
    """figures/ has plots; captions.md; discussion.md has two limitations; README exists."""
    figures = list((RESEARCH / "figures").glob("*"))
    assert len(figures) >= 1, "no figures found"
    captions = RESEARCH / "figures" / "captions.md"
    assert captions.exists(), "captions.md missing"

    discussion = RESEARCH / "discussion.md"
    assert discussion.exists(), "discussion.md missing"
    text = discussion.read_text(encoding="utf-8")
    assert "3 年" in text or "3年" in text, "discussion missing 3-year limitation"
    assert "未成交委託簿" in text, "discussion missing LOB limitation"

    readme = RESEARCH / "README.md"
    assert readme.exists(), "README.md missing"


def test_handoff_package():
    """Full handoff package integrity: structure complete, discussion has 2 limitations, tables readable."""
    required_dirs = ["sections", "tables", "figures"]
    for d in required_dirs:
        assert (RESEARCH / d).is_dir(), f"missing dir {d}"

    required_files = [
        "discussion.md",
        "README.md",
        "figures/captions.md",
        "sections/model_validity.md",
        "sections/cross_horizon.md",
        "sections/methodology.md",
        "tables/model_validity.csv",
        "tables/cross_horizon.csv",
        "tables/model_ablation.csv",
        "tables/consolidated_results.csv",
    ]
    for f in required_files:
        p = RESEARCH / f
        assert p.exists(), f"missing {f}"
        assert p.stat().st_size > 0, f"{f} is empty"

    # discussion.md contains both limitation statements.
    discussion = (RESEARCH / "discussion.md").read_text(encoding="utf-8")
    assert "3 年" in discussion or "3年" in discussion
    assert "未成交委託簿" in discussion

    # All data tables loadable with expected columns.
    mv = pd.read_csv(RESEARCH / "tables" / "model_validity.csv")
    assert {"lookback", "1", "3", "5", "20"}.issubset(set(mv.columns))
    assert mv.shape == (5, 5)
    ch = pd.read_csv(RESEARCH / "tables" / "cross_horizon.csv")
    assert len(ch) > 0
    ma = pd.read_csv(RESEARCH / "tables" / "model_ablation.csv")
    assert len(ma) > 0
    cr = pd.read_csv(RESEARCH / "tables" / "consolidated_results.csv")
    assert len(cr) > 0
