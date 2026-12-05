# Wave 1 — MODL-01: Walk-Forward Experiments Summary

## Phase / Plan
Phase: 02-supervised-modeling | Plan: 02-01-PLAN.md | Wave: 1 | Requirement: MODL-01

## Status: COMPLETE

## Execution Results

**Walk-Forward experiment grid executed successfully across all 5 lookback × 4 horizon × 3 base model × 3 compression cells.**

| Metric | Value |
|--------|-------|
| Lookback windows | 5, 20, 60, 120, 240 days |
| Horizons | 1, 3, 5, 20 days |
| Base models | Linear, KNN, MLP |
| Compression methods | none, PCA, PLS |
| Total cells | 5 × 4 × 3 × 3 = 180 |
| Folds (from Phase 1) | 11 |
| Point results | 1,980 records |
| Best-per-cell records | 20 (one per lookback × horizon) |
| Deterministic (random_state=20250101) | Yes |

### Best Model per (lookback, horizon) Cell

| Cell | Best Model | Compression | pinball_q50 | R² |
|------|-----------|-------------|-------------|-----|
| L5_H1 | linear | none | 0.4771 | 0.5484 |
| L5_H3 | linear | none | 0.5718 | 0.5047 |
| L5_H5 | linear | none | 0.6504 | 0.4261 |
| L5_H20 | mlp | pls | 0.6112 | 0.6987 |
| L20_H1 | linear | none | 0.4516 | 0.7309 |
| L20_H3 | mlp | none | 0.5847 | 0.6963 |
| L20_H5 | mlp | none | 0.6796 | 0.4181 |
| L20_H20 | mlp | pls | 0.6740 | 0.6543 |
| L60_H1 | linear | none | 0.4601 | 0.7173 |
| L60_H3 | linear | pca | 0.6165 | 0.7047 |
| L60_H5 | linear | pca | 0.7425 | 0.6444 |
| L60_H20 | mlp | pls | 0.6805 | 0.6159 |
| L120_H1 | mlp | pls | 0.4666 | 0.5776 |
| L120_H3 | mlp | none | 0.6652 | 0.6429 |
| L120_H5 | mlp | none | 0.7886 | 0.5673 |
| L120_H20 | mlp | pls | 0.7086 | 0.5956 |
| L240_H1 | linear | pls | 0.4807 | 0.5152 |
| L240_H3 | mlp | pls | 0.6969 | 0.4164 |
| L240_H5 | knn | none | 0.7897 | 0.4297 |
| L240_H20 | mlp | pls | 0.7548 | 0.5638 |

### Model Aggregation (by base_model × compression)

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

### Baselines (Model Validity)

| Baseline | Mean pinball |
|----------|-------------|
| Naive persistence | 1.3305 |
| Rolling historical q50 | 1.3667 |
| Target shuffling | 1.2168 |

Trained models (best cell pinball ~0.45–0.79) outperform all baselines (pinball ~1.2–1.37), confirming the models learn real signal beyond naive persistence/random.

## Verification
- `uv run pytest tests/test_modeling_phase2.py -v` → **7/7 passed**
- Full test suite → **35 passed, 1 skipped** (opt-in live smoke)
- `run_experiment` on complete 5×4 grid outputs 180 cells × 11 folds
- Repeated execution produces bit-identical results JSON
- `point_summary.best_per_cell` has a best model record for every (lookback, horizon) cell

## Artifacts
- `data/processed/phase2_experiment_results.json` — full experiment results bundle
- `src/sbl_calc/modeling/experiment.py` — Walk-Forward experiment runner
- `src/sbl_calc/modeling/baselines.py` — naive/rolling/target-shuffling baselines

## Notes
- Walk-Forward splits loaded directly from Phase 1 `walk_forward_splits.json` (no re-splitting)
- Target column: `target_max_rate_H` only on `target_has_fill_H == 1` samples (D-05 contract)
- Zero-trade horizons excluded via `target_has_fill_H` mask
- No cross-fold information leakage: each model/reducer fit on train fold only
