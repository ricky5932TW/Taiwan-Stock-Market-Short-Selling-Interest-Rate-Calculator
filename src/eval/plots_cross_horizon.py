"""Cross-horizon relationship visualization (EVAL-02).

Produces:
- Survival probability term structure curves
- Pareto frontier plots (with strategy tags)
- Information Decay (feature weight migration) plot
- Single / multi-horizon violation comparison plot
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "term_structure_plot",
    "pareto_plot",
    "information_decay_plot",
    "violation_comparison_plot",
]


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def term_structure_plot(
    survival_df: pd.DataFrame,
    path: Path,
    horizons: tuple[int, ...] = (1, 3, 5, 20),
    title: str = "Survival Probability Term Structure\nS(H | r) = 1 - P(fill | r, H)",
) -> Path:
    """Draw S(H|r) curves for each horizon over rates."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cols = [f"S_H{h}" for h in horizons]
    for c in cols:
        ax.plot(survival_df["rate"], survival_df[c], marker="o", label=c.replace("S_H", "H = "))
    ax.set_xlabel("Rate r")
    ax.set_ylabel("Survival probability S(H | r)")
    ax.set_title(title, fontsize=12, pad=12)
    ax.legend(title="Horizon")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    return _save(fig, path)


def pareto_plot(
    frontier_points: dict[int, list[dict[str, float]]],
    tagged: dict[int, dict[str, dict[str, float] | None]] | None,
    path: Path,
    title: str = "Fill Rate × Expected Return Pareto Frontier",
) -> Path:
    """Draw Pareto frontier points per horizon with strategy tags."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    horizons = sorted(frontier_points.keys())
    colors = {1: "#1f77b4", 3: "#ff7f0e", 5: "#2ca02c", 20: "#d62728"}

    ax = axes[0]
    for H in horizons:
        pts = frontier_points.get(H, [])
        if not pts:
            continue
        rates = [p["rate"] for p in pts]
        ers = [p["expected_return"] for p in pts]
        ax.scatter(rates, ers, label=f"H={H}", color=colors.get(H, "gray"), s=30, alpha=0.7)
        # Connect frontier points sorted by rate.
        pts_sorted = sorted(pts, key=lambda p: p["rate"])
        ax.plot(
            [p["rate"] for p in pts_sorted],
            [p["expected_return"] for p in pts_sorted],
            color=colors.get(H, "gray"),
            linewidth=1,
            alpha=0.5,
        )
    ax.set_xlabel("Rate r")
    ax.set_ylabel("Expected return E[return(r, H)]")
    ax.set_title("Pareto Frontiers by Horizon", fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    # Strategy tags on the first horizon (representative).
    if tagged:
        H = horizons[0]
        tags = tagged.get(H, {})
        for label, key in (("Conservative", "conservative"), ("Balanced", "balanced"), ("Aggressive", "aggressive")):
            pt = tags.get(key)
            if pt is None:
                continue
            ax.scatter(
                [pt["rate"]],
                [pt["expected_return"]],
                s=120,
                label=f"{label} (H={H})",
                marker="*",
                edgecolor="black",
                linewidth=1,
            )
        ax.set_xlabel("Rate r")
        ax.set_ylabel("Expected return")
        ax.set_title("Strategy Tags (representative horizon)", fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    return _save(fig, path)


def information_decay_plot(
    migration_df: pd.DataFrame,
    decay: dict[str, Any],
    path: Path,
    title: str = "Information Decay: Feature Weight Migration Across Horizons",
) -> Path:
    """Draw feature weight migration across horizons as a line chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    horizons = [1, 3, 5, 20]
    for _, row in migration_df.iterrows():
        feat = row["feature"]
        vals = [row[f"H{h}"] for h in horizons]
        ax.plot(horizons, vals, marker="o", label=feat, alpha=0.8)
    ax.set_xlabel("Horizon (days)")
    ax.set_ylabel("Attribution weight")
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xticks(horizons)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    return _save(fig, path)


def violation_comparison_plot(
    violation: dict[str, Any],
    path: Path,
    title: str = "Single / Multi-Horizon Violation Rate Comparison",
) -> Path:
    """Draw quantile crossing + cross-horizon conflict rates as a bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    labels: list[str] = []
    values: list[float] = []
    for H, rate in violation.get("per_horizon_crossing", {}).items():
        labels.append(f"H{H} crossing")
        values.append(rate)
    for pair, rate in violation.get("cross_horizon_conflicts", {}).items():
        labels.append(f"{pair} conflict")
        values.append(rate)
    labels.append("Overall")
    values.append(violation.get("overall_violation_rate", 0.0))

    colors = ["#1f77b4"] * len(values)
    ax.bar(labels, values, color=colors, alpha=0.8, edgecolor="black")
    ax.axhline(y=0.05, color="red", linestyle="--", linewidth=1, label="5% threshold")
    ax.set_ylabel("Violation rate")
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_ylim(0, max(0.1, max(values) * 1.2 if values else 0.1))
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    return _save(fig, path)
