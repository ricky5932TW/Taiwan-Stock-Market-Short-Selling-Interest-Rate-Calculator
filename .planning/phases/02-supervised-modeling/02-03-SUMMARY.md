# Wave 3 — MODL-03: Multi-horizon Joint Pinball Loss + Quantile Calibration Summary

## Phase / Plan
Phase: 02-supervised-modeling | Plan: 02-03-PLAN.md | Wave: 3 | Requirement: MODL-03

## Status: COMPLETE

## Execution Results

**Multi-horizon joint QuantileRegressorEnsemble with single/joint/none calibration executed across all folds × lookbacks × calibration modes.**

## QuantileRegressorEnsemble Verification

| Check | Result |
|-------|--------|
| Quantiles order (0.1, 0.25, 0.5, 0.75, 0.9) | Preserved |
| predict output shape (n_rows, n_quantiles) | Correct |
| calibrate_single_horizon per-horizon offsets | Correct |
| calibrate_joint_horizon shared offsets | Correct |
| apply_offsets monotone repair → crossing rate = 0 | Correct |
| evaluate_calibration pooled + per_horizon | Correct |

## Multi-horizon Joint Quantile Results

### Calibration Mode Comparison

| Calibration Mode | Mean Joint Pinball | Mean Crossing Rate | Mean Calibration Error | N |
|-----------------|-------------------|-------------------|----------------------|---|
| joint | 0.8736 | 0.0000 | 0.0573 | 55 |
| none | 0.8752 | 0.0000 | 0.2762 | 55 |
| single | 0.8731 | 0.0000 | 0.0593 | 55 |

### Key Findings

1. **Joint vs None calibration:** Joint calibration reduces mean calibration error from 0.276 → 0.057 (79% improvement) with essentially identical joint pinball (0.8736 vs 0.8752).

2. **Joint vs Single calibration:** Nearly identical performance — joint pinball 0.8736 vs 0.8731, calibration error 0.057 vs 0.059. Joint horizon (shared offsets) is slightly better calibrated.

3. **Crossing rate = 0.0** for all modes — monotone repair (`apply_offsets` with `np.maximum.accumulate`) successfully eliminates all quantile crossings.

4. **Per-horizon breakdown available** for H1/H3/H5/H20 crossing rate and calibration error, enabling direct single-vs-multi-horizon comparison.

## Verification
- `uv run pytest tests/test_modeling_phase2.py -v` → **7/7 passed**
- Quantile/calibration unit tests pass (`-k "quantile or calibrate or crossing or calibration"`)
- Full test suite → **35 passed, 1 skipped**
- QuantileRegressorEnsemble predict shape (n_rows, n_quantiles) confirmed
- Single/joint offsets correctly produced; apply_offsets monotone repair → crossing rate 0
- evaluate_calibration returns pooled + per_horizon layers
- quantile_results covers 3 calibration modes × every (fold, lookback)
- per_horizon contains all 4 horizons' crossing_rate and mean_calibration_error
- quantile_summary.by_calibration contains all 3 calibration modes' aggregate

## Artifacts
- `data/processed/phase2_experiment_results.json` — quantile_results + quantile_summary
- `src/sbl_calc/modeling/models.py` — QuantileRegressorEnsemble (SGD pinball per level)
- `src/sbl_calc/modeling/calibration.py` — calibrate_single_horizon / calibrate_joint_horizon / apply_offsets / evaluate_calibration
- `src/sbl_calc/modeling/metrics.py` — pinball_loss, multi_horizon_pinball_loss, quantile_crossing_rate, mean_calibration_error
- `src/sbl_calc/modeling/experiment.py` — Walk-Forward runner with quantile none/single/joint modes

## Notes
- Calibration uses training-fold tail slice only (calibration_tail_frac=0.2, min=50 rows), strictly before val window — no future leakage
- apply_offsets enforces monotone non-decreasing quantiles via np.maximum.accumulate
- Joint pinball stacked across all horizons/rows for a single scalar model-selection objective
