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
        ax.plot(survival_df["rate"], survival_df[c], marker="o", markersize=4, label=c.replace("S_H", "H = "))
    ax.set_xlabel("Ask rate r (%/yr)")
    ax.set_ylabel("Survival probability S(H | r)")
    ax.set_title(title, fontsize=12, pad=12)
    ax.legend(title="Horizon")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    return _save(fig, path)


def pareto_plot(
    frontier_points: dict[int, list[dict[str, float]]],
    tagged: dict[int, dict[str, dict[str, float] | None]] | None,
    path: Path,
    title: str = "Fill Rate × Expected Return Pareto Frontier",
    representative_horizon: int | None = None,
) -> Path:
    """Draw Pareto frontier points (Fill Rate vs Expected Return) per horizon with strategy tags."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    horizons = sorted(frontier_points.keys())
    colors = {1: "#1f77b4", 3: "#ff7f0e", 5: "#2ca02c", 20: "#d62728"}

    ax = axes[0]
    for H in horizons:
        pts = frontier_points.get(H, [])
        if not pts:
            continue
        pts_sorted = sorted(pts, key=lambda p: p["fill_rate"])
        fills = [p["fill_rate"] for p in pts_sorted]
        ers = [p["expected_return"] for p in pts_sorted]
        ax.plot(
            fills,
            ers,
            color=colors.get(H, "gray"),
            linewidth=1.5,
            alpha=0.75,
            label=f"H={H}",
        )
        ax.scatter(fills, ers, color=colors.get(H, "gray"), s=25, alpha=0.8)
    ax.set_xlabel("Fill Rate P(fill | r, H)")
    ax.set_ylabel("Expected Return E[R_ann(r, H)] (%/yr)")
    ax.set_title("Pareto Frontiers by Horizon", fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    if tagged and horizons:
        H = representative_horizon if representative_horizon in horizons else horizons[0]
        pts = sorted(frontier_points.get(H, []), key=lambda p: p["fill_rate"])
        if pts:
            ax.plot(
                [p["fill_rate"] for p in pts],
                [p["expected_return"] for p in pts],
                color=colors.get(H, "gray"),
                linewidth=1.5,
                alpha=0.45,
                label=f"Frontier (H={H})",
            )
        tags = tagged.get(H, {})
        tag_colors = {"conservative": "#2ca02c", "balanced": "#1f77b4", "aggressive": "#d62728"}
        for label, key in (("Conservative", "conservative"), ("Balanced", "balanced"), ("Aggressive", "aggressive")):
            pt = tags.get(key)
            if pt is None:
                continue
            ax.scatter(
                [pt["fill_rate"]],
                [pt["expected_return"]],
                s=160,
                color=tag_colors[key],
                label=f"{label} (r={pt['rate']:.2f}%, fill={pt['fill_rate']:.2f})",
                marker="*",
                edgecolor="black",
                linewidth=0.8,
                zorder=5,
            )
        ax.set_xlabel("Fill Rate P(fill | r, H)")
        ax.set_ylabel("Expected Return E[R_ann(r, H)] (%/yr)")
        ax.set_title(f"Strategy Tags (H={H})", fontsize=12)
        ax.legend(fontsize=8)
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
    comparison: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Draw quantile crossing + cross-horizon conflict rates as a bar chart.

    When ``comparison`` (mapping mode name -> violation dict, e.g.
    ``{"none": ..., "single": ..., "joint": ...}``) is provided, draws grouped
    bars across calibration modes so single vs multi-horizon calibration
    differences are directly visible.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    def _extract_series(v: dict[str, Any]) -> tuple[list[str], list[float]]:
        lbls: list[str] = []
        vals: list[float] = []
        for H, rate in v.get("per_horizon_crossing", {}).items():
            lbls.append(f"H{H} crossing")
            vals.append(float(rate))
        for pair, rate in v.get("cross_horizon_conflicts", {}).items():
            lbls.append(f"{pair}\nconflict")
            vals.append(float(rate))
        lbls.append("Mean\nconflict")
        vals.append(float(v.get("mean_conflict_rate", v.get("overall_violation_rate", 0.0))))
        lbls.append("Overall")
        vals.append(float(v.get("overall_violation_rate", 0.0)))
        return lbls, vals

    if comparison and len(comparison) > 1:
        modes = list(comparison.keys())
        labels, _ = _extract_series(comparison[modes[0]])
        x = np.arange(len(labels))
        width = 0.8 / len(modes)
        mode_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        max_val = 0.0
        for idx, mode in enumerate(modes):
            _, vals = _extract_series(comparison[mode])
            max_val = max(max_val, max(vals) if vals else 0.0)
            offset = (idx - (len(modes) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=mode_colors[idx % len(mode_colors)],
                alpha=0.85,
                edgecolor="black",
                linewidth=0.5,
                label=f"mode={mode}",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, max(0.1, max_val * 1.25))
    else:
        labels, values = _extract_series(violation)
        ax.bar(labels, values, color="#1f77b4", alpha=0.8, edgecolor="black")
        ax.set_ylim(0, max(0.1, (max(values) * 1.25) if values else 0.1))
        ax.tick_params(axis="x", rotation=25)

    ax.axhline(y=0.05, color="red", linestyle="--", linewidth=1, label="5% reference")
    ax.set_ylabel("Violation rate")
    ax.set_title(title, fontsize=12, pad=12)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    return _save(fig, path)
