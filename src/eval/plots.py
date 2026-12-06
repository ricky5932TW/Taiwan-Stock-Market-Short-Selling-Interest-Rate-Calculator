"""High-quality chart output for EVAL-01 model validity.

Produces:
- Lookback × Horizon Pinball Loss improvement-rate heatmap
- Walk-Forward Out-of-Fold calibration curve
- PIT histogram
- Feature attribution comparison (compressed vs uncompressed)

All figures saved to ``research/figures/`` for EVAL-03 consumption.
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
    "heatmap",
    "calibration_curve",
    "pit_histogram",
    "feature_attribution_comparison",
]


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def heatmap(
    heatmap_df: pd.DataFrame,
    path: Path,
    title: str = "Pinball Loss Improvement Rate Heatmap\n(Model vs Best Baseline)",
) -> Path:
    """Draw a Lookback × Horizon improvement-rate heatmap (pure matplotlib)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    data = heatmap_df.values
    vmax = np.nanmax(np.abs(data)) if np.any(np.isfinite(data)) else 1.0
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns)
    ax.set_yticks(range(len(heatmap_df.index)))
    ax.set_yticklabels(heatmap_df.index)
    ax.set_xlabel("Prediction horizon (days)")
    ax.set_ylabel("Lookback window (days)")
    ax.set_title(title, fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Improvement rate")
    # Annotate cells with values.
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isfinite(val):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(val) > vmax * 0.5 else "black",
                    fontsize=9,
                )
    plt.tight_layout()
    return _save(fig, path)


def calibration_curve(
    per_level: list[dict[str, Any]],
    mean_calibration_error: float,
    path: Path,
    title: str = "Walk-Forward Out-of-Fold Calibration Curve",
) -> Path:
    """Draw empirical coverage vs nominal quantile."""
    fig, ax = plt.subplots(figsize=(6, 5))
    qs = [p["quantile"] for p in per_level]
    covs = [p["coverage"] for p in per_level]
    errs = [p["calibration_error"] for p in per_level]
    ax.plot(qs, qs, "k--", label="Perfect calibration", linewidth=1.5)
    ax.plot(qs, covs, "o-", color="#1f77b4", label="Out-of-Fold", markersize=6)
    ax.fill_between(
        qs,
        np.array(covs) - np.array(errs),
        np.array(covs) + np.array(errs),
        color="#1f77b4",
        alpha=0.2,
        label="± cal. error",
    )
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"{title}\n(mean calibration error = {mean_calibration_error:.4f})", fontsize=12, pad=12)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return _save(fig, path)


def pit_histogram(
    pit_result: dict[str, Any],
    path: Path,
    title: str = "PIT Histogram (Out-of-Fold)",
) -> Path:
    """Draw the Probability Integral Transform histogram."""
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = pit_result.get("counts", [])
    bin_edges = pit_result.get("bin_edges", [])
    if counts:
        bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(counts))]
        width = bin_edges[1] - bin_edges[0] if len(bin_edges) > 1 else 0.1
        ax.bar(bin_centers, counts, width=width * 0.9, alpha=0.7, color="#1f77b4", edgecolor="black", label="OOF PIT")
    n_bins = len(counts) if counts else 10
    uniform_ref = pit_result.get("n", 0) / n_bins if pit_result.get("n") else 0
    ax.axhline(
        y=uniform_ref,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Uniform reference",
    )
    ax.set_xlabel("PIT value")
    ax.set_ylabel("Count")
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return _save(fig, path)


def feature_attribution_comparison(
    before: dict[str, Any],
    after: dict[str, Any],
    path: Path,
    title: str = "Feature Attribution: Before vs After Compression",
    top_n: int = 15,
) -> Path:
    """Draw a side-by-side bar chart of feature importance before/after compression."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def _plot(ax, data, subtitle):
        items = data.get("feature_importances", [])[:top_n]
        if not items:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(subtitle)
            return
        feats = [it["feature"] for it in items][::-1]
        vals = [it["importance"] for it in items][::-1]
        ax.barh(feats, vals, color="#1f77b4", alpha=0.8)
        ax.set_xlabel("Importance")
        ax.set_title(subtitle, fontsize=11)
        ax.grid(alpha=0.3, axis="x")

    _plot(axes[0], before, "Before compression (none)")
    _plot(axes[1], after, "After compression")
    fig.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    return _save(fig, path)
