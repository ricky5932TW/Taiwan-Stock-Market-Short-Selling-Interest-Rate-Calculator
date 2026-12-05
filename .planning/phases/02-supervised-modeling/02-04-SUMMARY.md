# Wave 4 — MODL-04: Model Bundle Export + Standalone Inference Parity Summary

## Phase / Plan
Phase: 02-supervised-modeling | Plan: 02-04-PLAN.md | Wave: 4 | Requirement: MODL-04

## Status: COMPLETE

## Execution Results

**Model bundle export + standalone inference parity executed across all 20 (lookback, horizon) cells.**

## Model Bundle Export

| Artifact | Path | Description |
|----------|------|-------------|
| Model bundle | `data/processed/phase2_model_bundle.joblib` | Serialized model bundles (joblib), one cell per (lookback, horizon) |
| Manifest | `data/processed/phase2_model_bundle.manifest.json` | schema_version, cells list, train_end |

### Manifest Contents

```json
{
  "schema_version": 1,
  "model_bundle": "data\\processed\\phase2_model_bundle.joblib",
  "cells": [
    "L120_H1", "L120_H20", "L120_H3", "L120_H5",
    "L20_H1", "L20_H20", "L20_H3", "L20_H5",
    "L240_H1", "L240_H20", "L240_H3", "L240_H5",
    "L5_H1", "L5_H20", "L5_H3", "L5_H5",
    "L60_H1", "L60_H20", "L60_H3", "L60_H5"
  ],
  "train_end": "2025-07-15"
}
```

### Bundle Cells (20 total — one per lookback × horizon)

| Cell | Best Model | Compression |
|------|-----------|-------------|
| L5_H1 | linear | none |
| L5_H3 | linear | none |
| L5_H5 | linear | none |
| L5_H20 | mlp | pls |
| L20_H1 | linear | none |
| L20_H3 | mlp | none |
| L20_H5 | mlp | none |
| L20_H20 | mlp | pls |
| L60_H1 | linear | none |
| L60_H3 | linear | pca |
| L60_H5 | linear | pca |
| L60_H20 | mlp | pls |
| L120_H1 | mlp | pls |
| L120_H3 | mlp | none |
| L120_H5 | mlp | none |
| L120_H20 | mlp | pls |
| L240_H1 | linear | pls |
| L240_H3 | mlp | pls |
| L240_H5 | knn | none |
| L240_H20 | mlp | pls |

Each cell contains: `model`, `feature_columns`, `medians` (train medians), `scaler` — ready for Phase 5 load_and_predict inference.

## Standalone Inference Parity Verification

| Check | Result |
|-------|--------|
| load_and_predict loads bundle, predicts finite outputs | Pass |
| Output shape matches input feature frame row count | Pass |
| All predictions are finite floats | Pass |
| Same bundle + same input → bit-identical predictions (reproducible) | Pass |
| load_and_predict contains no fit/train/training logic | Pass (pure joblib.load + predict) |
| Bundle feature_columns match Phase 1 `list_feature_columns` | Pass |
| Missing values imputed with cell train medians (training-serving parity) | Pass |
| Maximal causal training set (trade_date < last fold val_start) | Pass |

## Training Data Boundary
- Training data cutoff: all trade_date < last fold val_start (2025-07-15)
- Train medians computed from this same causal training set only
- Medians serialized alongside model to prevent training-serving skew

## Verification
- `uv run pytest tests/test_modeling_phase2.py -v` → **7/7 passed**
- Full test suite → **35 passed, 1 skipped**
- `train_and_export` reads experiment results `point_summary.best_per_cell` and fits each cell's best model
- Manifest + joblib bundle written atomically
- Round-trip read of experiment JSON + bundle verified
- `load_and_predict` bit-identical on repeated calls

## Artifacts
- `data/processed/phase2_model_bundle.joblib` — serialized model bundles (37.6 MB)
- `data/processed/phase2_model_bundle.manifest.json` — bundle manifest (schema_version, cells, train_end)
- `src/sbl_calc/modeling/export.py` — train_and_export + load_and_predict

## Notes
- `load_and_predict` contains zero training code — pure load + predict (MODL-04 serving boundary)
- Bundle is Phase 5's sole inference input contract
- Training-serving parity: feature columns from Phase 1 `build_symbol_features`; imputation uses cell train medians
