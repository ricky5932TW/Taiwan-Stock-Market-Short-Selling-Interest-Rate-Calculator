# Wave 2 — MODL-02: Feature Compression Ablation Summary

## Phase / Plan
Phase: 02-supervised-modeling | Plan: 02-02-PLAN.md | Wave: 2 | Requirement: MODL-02

## Status: COMPLETE

## Execution Results

**Feature compression ablation (none / PCA / PLS) executed and compared across all 3 base models × 5 lookback × 4 horizon cells.**

## Compression Fit/Predict Verification

| Compression Method | Fit/Predict OK | Output Shape Consistent | Deterministic |
|-------------------|---------------|------------------------|---------------|
| none | Yes | Yes | Yes |
| PCA | Yes | Yes | Yes |
| PLS | Yes | Yes | Yes |

- PCA `n_components` accepts int (absolute dimension) or float in (0,1) (explained variance ratio)
- PLS `n_components` is int (number of components)
- Compressor + StandardScaler fit on train fold only; validation fold transform only — no leakage

## Compression Ablation Results (by base_model × compression)

| Model | Compression | Mean R² | Mean MAE | Mean pinball_q50 | N |
|-------|-------------|---------|----------|-------------------|---|
| knn | none | 0.3789 | 1.7788 | 0.8894 | 220 |
| knn | pca | 0.3531 | 1.8260 | 0.9130 | 220 |
| knn | pls | 0.4013 | 1.7549 | 0.8774 | 220 |
| linear | none | 0.1133 | 1.9634 | 0.9817 | 220 |
| linear | pca | 0.4021 | 1.7680 | 0.8840 | 220 |
| linear | pls | 0.2304 | 1.8910 | 0.9455 | 220 |
| mlp | none | -0.6960 | 2.5224 | 1.2612 | 220 |
| mlp | pca | -0.4279 | 2.4053 | 1.2026 | 220 |
| mlp | pls | -0.1706 | 2.0932 | 1.0466 | 220 |

## Key Findings

**Linear Regression:**
- PCA dramatically improves linear: R² 0.113 → 0.402 (+255%), pinball 0.982 → 0.884 (-10%)
- PLS moderate improvement: R² 0.113 → 0.230 (+103%), pinball 0.982 → 0.946 (-4%)

**KNN:**
- PLS slightly better than none: pinball 0.889 → 0.877 (-1.4%)
- PCA slightly worse than none: pinball 0.889 → 0.913 (+2.7%)

**MLP:**
- PLS best: pinball 1.261 → 1.047 (-17%), R² -0.696 → -0.171
- PCA second: pinball 1.261 → 1.203 (-5%)

**Overall:** Compression helps Linear and MLP most; KNN is relatively insensitive. PLS tends to edge out PCA for pinball_q50 on most models.

## Stability (Cross-Fold Standard Deviation)
Per-cell pinball_q50 standard deviations are available in the experiment results JSON `point_results` / `point_summary.by_model` for computing cross-fold stability. The best-per-cell table shows which compression mode wins per cell.

## Verification
- `uv run pytest tests/test_modeling_phase2.py -v` → **7/7 passed**
- Compression unit tests (`-k compression`) pass
- Full test suite → **35 passed, 1 skipped**
- `CompressedRegressor` three modes fit/predict correct with consistent output shapes
- PCA float n_components = explained variance ratio; int = absolute dimension; PLS int = components
- Same input → bit-identical output (random_state=20250101)

## Artifacts
- `data/processed/phase2_experiment_results.json` — ablation results (point_summary.by_model, point_summary.best_per_cell)
- `src/sbl_calc/modeling/models.py` — CompressedRegressor (none/PCA/PLS)
- `src/sbl_calc/modeling/experiment.py` — Walk-Forward runner with compression_methods=('none','pca','pls')

## Notes
- Compressor/scaler fit on train fold only — no data leakage
- Results structure supports deriving per-(base_model, compression) mean pinball + std for stability comparison
- Per-cell compression gain quantifiable: (no_compression_pinball - best_compression_pinball) / no_compression_pinball
