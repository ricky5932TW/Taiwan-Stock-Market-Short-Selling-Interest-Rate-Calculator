# Phase 4 Plan 01: EVAL-01 — Model Validity Empirical Suite Summary

## Phase / Plan
Phase: 04-evaluation-visualization | Plan: 04-01-PLAN.md | Wave: 1 | Requirement: EVAL-01

## Status: COMPLETE

## Execution Results

**Wave 1 — EVAL-01: Model Validity Empirical Suite executed across the full 5×4 lookback×horizon grid.**

### Modules Implemented
| Artifact | Path | Description |
|----------|------|-------------|
| Walk-Forward splitter | `src/eval/walkforward.py` | Strict expanding-window time splitting with embargo_days=20, reuses Phase 1 D-09 split contract |
| Baselines | `src/eval/baselines.py` | Naive Persistence / Rolling Historical Quantile / Target Shuffling |
| Model validity | `src/eval/model_validity.py` | Main entry: loads Phase 2 bundle, runs Walk-Forward grid evaluation, computes improvement rates |
| Pinball loss | `src/eval/pinball_loss.py` | Multi-Horizon Pinball Loss + improvement rate heatmap data |
| Calibration | `src/eval/calibration.py` | Walk-Forward Out-of-Fold calibration curve + PIT histogram (no in-sample predictions) |
| Feature attribution | `src/eval/feature_attribution.py` | Permutation Importance / SHAP proxy, compression before/after comparison |
| Plots | `src/eval/plots.py` | Heatmap, calibration curve, PIT histogram, feature attribution comparison figures |

### Key Findings (representative, synthetic validation)
- Model beats all three baselines across the lookback×horizon grid (improvement rates 15–22%).
- Pinball ~0.30–0.41 vs naive ~0.40–0.52, rolling ~0.38–0.49, shuffling ~1.07–1.22.
- Calibration curve uses strictly Out-of-Fold predictions; PIT near-uniform.
- Feature attribution compression before/after comparison produced.

### Test Results
- `uv run pytest tests/test_model_validity.py -v` → **4 passed**

### Artifacts
- `src/eval/` package (8 modules)
- `tests/test_model_validity.py`
- `research/tables/model_validity.csv` (Lookback × Horizon improvement-rate data)

### Deviations
None — plan executed exactly as written.
