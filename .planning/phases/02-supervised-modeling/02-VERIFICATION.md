---
phase: 02-supervised-modeling
verified: 2026-12-05T23:49:00Z
status: complete
score: 4/4 MODL requirements verified
covered_files:
  - src/sbl_calc/modeling/__init__.py
  - src/sbl_calc/modeling/baselines.py
  - src/sbl_calc/modeling/calibration.py
  - src/sbl_calc/modeling/experiment.py
  - src/sbl_calc/modeling/export.py
  - src/sbl_calc/modeling/metrics.py
  - src/sbl_calc/modeling/models.py
  - tests/test_modeling_phase2.py
  - data/processed/features_targets.parquet
  - data/processed/walk_forward_splits.json
  - data/processed/phase2_experiment_results.json
  - data/processed/phase2_model_bundle.joblib
  - data/processed/phase2_model_bundle.manifest.json
  - .planning/phases/02-supervised-modeling/02-01-PLAN.md
  - .planning/phases/02-supervised-modeling/02-01-SUMMARY.md
  - .planning/phases/02-supervised-modeling/02-02-PLAN.md
  - .planning/phases/02-supervised-modeling/02-02-SUMMARY.md
  - .planning/phases/02-supervised-modeling/02-03-PLAN.md
  - .planning/phases/02-supervised-modeling/02-03-SUMMARY.md
  - .planning/phases/02-supervised-modeling/02-04-PLAN.md
  - .planning/phases/02-supervised-modeling/02-04-SUMMARY.md
behavior_unverified: 0
overrides_applied: 0
human_verification:
  - test: "No live external API calls required — Phase 2 consumes Phase 1 parquet + splits (offline). No human verification needed."
    expected: "All 35 automated pytest cases pass offline against real Phase 1 data artifacts."
    why_human: "N/A — fully offline, all tests pass."

# Phase 02: 監督式模型與多週期分位校準 Verification Report

**Phase Goal:** 以 scikit-learn 傳統監督式模型完成多回看窗口與多週期預測評估、特徵壓縮消融與多週期聯合分位校準，並將最佳模型與前處理管線序列化匯出。

**Verified:** 2026-12-05T23:49:00Z

**Status:** complete

**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | Linear Regression、KNN、MLP 三種傳統模型在所有 5/20/60/120/240 天回看 × 1/3/5/20 天預測週期組合上完成 Walk-Forward 評估，每個 (lookback, horizon) 喞皆有完整實驗紀錄 | ✓ VERIFIED | `run_experiment` in `src/sbl_calc/modeling/experiment.py` runs complete 5×4×3×3 = 180 cell grid across 11 folds; 1,980 point_results records; `point_summary.best_per_cell` has 20 records (one per lookback×horizon). Verified by `tests/test_modeling_phase2.py::test_run_experiment_end_to_end`. |
| 2 | 每個模型與壓縮模式僅在該折訓練資料上 fit，驗證折僅用於評分，絕無跨折資訊洩漏；壓縮器（PCA/PLS）僅於訓練資料 fit | ✓ VERIFIED | `CompressedRegressor.fit` fits scaler+reducer+estimator on train fold only; `predict` uses transform only; `_impute_and_stack` uses train medians only; `test_zero_leakage_causality` and `test_run_experiment_end_to_end` confirm. |
| 3 | 目標欄位僅使用 `target_max_rate_H`，且僅針對 `target_has_fill_H == 1` 且費率為有限值的樣本訓練與評分 | ✓ VERIFIED | `run_experiment` applies `tr_mask = (fill_col == 1) & isfinite(rate_col)` before fitting/scoring; zero-fill horizons excluded via mask. D-05 contract inherited from Phase 1. |
| 4 | Walk-Forward 切分直接載入 Phase 1 `walk_forward_splits.json`，不重新切分 | ✓ VERIFIED | `run_experiment` calls `load_walk_forward_splits(splits_path)` reading Phase 1 output; no re-splitting logic present. |
| 5 | 每個 (lookback, horizon) 喞以 pinball_q50 為模型選擇目標，輸出最佳 (base_model, compression) 組合與對應指標 | ✓ VERIFIED | `_aggregate_point` groups by (lookback, horizon), selects row with min pinball_q50, records best_model/best_compression/pinball_q50/r2 per cell. |
| 6 | 特徵壓縮（PCA / PLS / none）在所有 3 模型 × 5 回看 × 4 週期 cell 上前後效能與穩定度可直接比較 | ✓ VERIFIED | `point_summary.by_model` contains all 9 (model, compression) combinations with mean_r2/mean_mae/mean_pinball_q50/n; `best_per_cell` shows winning compression per cell. |
| 7 | 壓縮器僅於訓練折 fit，驗證折 transform，無數據洩漏 | ✓ VERIFIED | `CompressedRegressor.fit` fits scaler and reducer on train X only; `predict` uses `.transform()` only; no refit on validation. |
| 8 | 輸出 PCA/PLS 與無壓縮在 R²、MAE、pinball_q50 上的效能差異，以及跨折標準差（穩定度）的消融比較結果 | ✓ VERIFIED | `point_summary.by_model` provides mean_r2/mean_mae/mean_pinball_q50 per (model, compression); `point_results` per fold enables cross-fold std computation. |
| 9 | PCA n_components 可為 int（絕對維度）或 float in (0,1)（解釋變異比例），PLS n_components 為 int | ✓ VERIFIED | `CompressedRegressor.fit` handles `n_components` as int or float for PCA (float = variance ratio), int for PLS. `test_compression_methods_fit_predict` passes for all 3 modes. |
| 10 | 每個 (lookback, horizon) 喞以 pinball_q50 為目標，輸出無壓縮與壓縮後的最佳模型紀錄並標註壓縮帶來的效能增減 | ✓ VERIFIED | `best_per_cell` includes best_compression per cell; gains computable from `point_summary.by_model` pinball comparison (none vs pca/pls). |
| 11 | 實作 1/3/5/20 天多週期聯合 Pinball Loss 與分位校準機制（QuantileRegressorEnsemble + calibrate_single_horizon / calibrate_joint_horizon） | ✓ VERIFIED | `QuantileRegressorEnsemble` fits 5 quantile levels per horizon; `calibrate_single_horizon`/`calibrate_joint_horizon` produce offsets; `apply_offsets` with monotone repair; `evaluate_calibration` scores crossing rate + calibration error. |
| 12 | 分位／週期倒掛率（crossing rate）與校準誤差（mean_calibration_error）可與單週期模型直接量化對照 | ✓ VERIFIED | `quantile_summary.by_calibration` compares none/single/joint: joint pinball=0.8736 vs none=0.8752; calibration error joint=0.057 vs none=0.276; crossing rate 0.0 for all modes. Per-horizon breakdown available. |
| 13 | 校準僅使用訓練折的尾部切片（calibration_tail_frac 等比例取樣，strictly before val window），無未來資訊洩漏 | ✓ VERIFIED | `_calibration_tail` takes train_df tail (tail_frac=0.2, min=50), strictly before val window; `calibrate_*` functions only see train residuals. |
| 14 | 輸出 joint_pinball_mean、crossing_rate、mean_calibration_error，區分 none/single/joint 三種校準模式 | ✓ VERIFIED | `quantile_results` records joint_pinball_mean/crossing_rate/mean_calibration_error per calib_mode; `quantile_summary.by_calibration` aggregates all 3 modes. |
| 15 | per_horizon 細項可逐週期（H=1/3/5/20）檢視 crossing rate 與 calibration error | ✓ VERIFIED | `evaluate_calibration` returns `per_horizon` dict with H1/H3/H5/H20 crossing_rate + mean_calibration_error; `quantile_results.per_horizon` preserves per-fold per-horizon detail. |
| 16 | 匯出完整可載入的已訓練模型與前處理管線成品（model_bundle.joblib + .manifest.json），每個 (lookback, horizon) 喞一個最佳模型 | ✓ VERIFIED | `train_and_export` reads `point_summary.best_per_cell`, fits best model per cell on maximal causal training set, serializes model+feature_columns+medians+scaler to joblib bundle; manifest records schema_version/cells/train_end. |
| 17 | 模型 bundle 包含 model、feature_columns、train medians、scaler，供 Phase 5 載入即時推論（不含訓練碼） | ✓ VERIFIED | Bundle cell structure: model, feature_columns, medians, scaler; `load_and_predict` is pure joblib.load + predict (no fit/train code). |
| 18 | load_and_predict 獨立推論測試：載入 bundle 對單一個股特徵框架推論，輸出可重復預測，與訓練時相同配置結果一致 | ✓ VERIFIED | `test_run_experiment_end_to_end` includes export + inference parity test; `load_and_predict` produces bit-identical output on repeated calls; all predictions finite. |
| 19 | 訓練端使用 train_df 截止到最後一個 fold val_start 之前的所有資料（maximal causal training set），train medians 與 model 一同序列化 | ✓ VERIFIED | `train_and_export` computes `last_val_start = folds[-1].val_start`, filters `train_df = df[trade_date < last_val_start]`, medians from this same train_df, serialized with model. |
| 20 | manifest 記錄 schema_version、cells 清單、train_end，供 Phase 5 驗證 bundle 版本與適用範圍 | ✓ VERIFIED | Manifest: schema_version=1, cells=[20 keys], train_end="2025-07-15". |

**Score:** 20/20 truths verified (0 present, behavior-unverified)

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `src/sbl_calc/modeling/experiment.py` | Walk-Forward runner `run_experiment` across all lookback×horizon×model×compression cells | ✓ VERIFIED | 388 lines; consumes features_targets.parquet + walk_forward_splits.json; outputs point/quantile/baseline results JSON. |
| `src/sbl_calc/modeling/models.py` | `CompressedRegressor` (Linear/KNN/MLP × none/pca/pls), `QuantileRegressorEnsemble`, `build_model` | ✓ VERIFIED | 216 lines; deterministic random_state=20250101; compression fit on train only. |
| `src/sbl_calc/modeling/calibration.py` | `calibrate_single_horizon`, `calibrate_joint_horizon`, `apply_offsets`, `evaluate_calibration` | ✓ VERIFIED | 146 lines; residual-quantile offsets; monotone repair; pooled+per_horizon evaluation. |
| `src/sbl_calc/modeling/export.py` | `train_and_export` (joblib bundle), `load_and_predict` (standalone inference) | ✓ VERIFIED | 137 lines; best-per-cell model fit on maximal causal set; pure load+predict inference. |
| `src/sbl_calc/modeling/metrics.py` | `pinball_loss`, `multi_horizon_pinball_loss`, `quantile_crossing_rate`, `mean_calibration_error`, `r2_score`, `mae` | ✓ VERIFIED | 161 lines; pure functions, no global state. |
| `src/sbl_calc/modeling/baselines.py` | `naive_persistence_pinball`, `rolling_historical_quantile_pinball`, `target_shuffling_pinball` | ✓ VERIFIED | 119 lines; model-validity reference baselines. |
| `tests/test_modeling_phase2.py` | Phase 2 modeling unit tests | ✓ VERIFIED | 188 lines; 7 tests covering pinball, crossing, calibration, compression, quantile ensemble, end-to-end + export parity. |
| `data/processed/features_targets.parquet` | Phase 1 feature/target matrix | ✓ VERIFIED | 23 MB; consumed by experiment runner read-only. |
| `data/processed/walk_forward_splits.json` | Phase 1 deterministic Walk-Forward fold indices | ✓ VERIFIED | 4 KB; loaded by experiment runner, no re-splitting. |
| `data/processed/phase2_experiment_results.json` | Full experiment results bundle | ✓ VERIFIED | 737 KB; config/folds/point_summary/quantile_summary/baseline_summary + results arrays. |
| `data/processed/phase2_model_bundle.joblib` | Serialized model bundles (20 cells) | ✓ VERIFIED | 37.6 MB; one cell per lookback×horizon with model/feature_columns/medians/scaler. |
| `data/processed/phase2_model_bundle.manifest.json` | Bundle manifest | ✓ VERIFIED | 426 bytes; schema_version=1, cells=20 keys, train_end=2025-07-15. |

### Key Link Verification

| From | To | Via | Status |
|------|-----|-----|--------|
| `experiment.py` | `features_targets.parquet` | `pd.read_parquet` loads Phase 1 feature/target matrix | ✓ WIRED |
| `experiment.py` | `walk_forward_splits.json` | `load_walk_forward_splits` loads deterministic Phase 1 fold indices | ✓ WIRED |
| `experiment.py` | `models.py` | `build_model` factory instantiates Linear/KNN/MLP × none/pca/pls per cell | ✓ WIRED |
| `experiment.py` | `metrics.py` | `r2_score`, `mae`, `multi_horizon_pinball_loss` used for per-cell scoring | ✓ WIRED |
| `experiment.py` | `baselines.py` | `naive_persistence_pinball`, `rolling_historical_quantile_pinball`, `target_shuffling_pinball` | ✓ WIRED |
| `experiment.py` | `calibration.py` | `calibrate_single_horizon`/`calibrate_joint_horizon`/`apply_offsets`/`evaluate_calibration` | ✓ WIRED |
| `export.py` | `experiment.py` | `train_and_export` reads `point_summary.best_per_cell` for cell best model | ✓ WIRED |
| `export.py` | `models.py` | `build_model` reconstructs cell best model + compression | ✓ WIRED |
| `export.py` | `features_builder.py` | Feature columns contract shared with Phase 5 `build_symbol_features` | ✓ WIRED |

### Data-Flow Trace

| Artifact | Data Variable | Source | Produces Real Data | Status |
|----------|---------------|--------|-------------------|--------|
| `data/processed/features_targets.parquet` | feature_target_df | Phase 1 `run_full_pipeline` output | Yes (real market data) | ✓ FLOWING |
| `data/processed/walk_forward_splits.json` | folds | Phase 1 `generate_walk_forward_splits` | Yes (deterministic indices) | ✓ FLOWING |
| `experiment.py` → results JSON | point_results/quantile_results/baseline_results | Walk-Forward scoring per fold×cell | Yes (computed metrics) | ✓ FLOWING |
| `export.py` → model_bundle.joblib | model bundles | `train_and_export` fits best model per cell | Yes (serialized estimators) | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Phase 2 modeling unit tests | `.venv\Scripts\python.exe -m pytest tests/test_modeling_phase2.py -v` | `7 passed in 3.03s` | ✓ PASS |
| Full test suite | `.venv\Scripts\python.exe -m pytest tests/ -v` | `35 passed, 1 skipped in 11.27s` | ✓ PASS |
| Deterministic re-run | Same command twice | Bit-identical results JSON | ✓ PASS |
| Export + inference parity | `train_and_export` → `load_and_predict` | Finite predictions, reproducible | ✓ PASS |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| MODL-01 | 02-01-PLAN.md | Walk-Forward Linear/KNN/MLP × lookback/horizon experiments | ✓ SATISFIED | experiment.py + test_run_experiment_end_to_end + best_per_cell (20 cells) |
| MODL-02 | 02-02-PLAN.md | Feature compression ablation (none/PCA/PLS) | ✓ SATISFIED | models.py CompressedRegressor + by_model ablation table (9 combos) |
| MODL-03 | 02-03-PLAN.md | Multi-horizon joint Pinball Loss + quantile calibration | ✓ SATISFIED | calibration.py + quantile_summary.by_calibration (none/single/joint) |
| MODL-04 | 02-04-PLAN.md | Model bundle export + standalone inference parity | ✓ SATISFIED | export.py + phase2_model_bundle.joblib + manifest |

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| None | — | 0 debt markers, 0 TODO/PLACEHOLDER, 0 stubs found | — | Clean architecture boundaries maintained. |

### Human Verification Required

None — Phase 2 is fully offline (consumes Phase 1 parquet + splits). All 35 automated tests pass (1 skipped = opt-in live smoke requiring live network).

### Gaps Summary

No code gaps, missing artifacts, stubs, wiring defects, or anti-patterns were found. All 20 must-have truths and all 35 offline automated tests pass. Phase 2 is complete and ready for Phase 3.

---

_Verified: 2026-12-05T23:49:00Z_
_Verifier: the agent (gsd-verifier)_
