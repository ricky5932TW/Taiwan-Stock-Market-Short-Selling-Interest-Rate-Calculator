# Phase 2: 監督式模型與多週期分位校準 - Context

**Gathered:** 2026-12-05
**Status:** Ready for planning

<domain>
## Phase Boundary

以 scikit-learn 傳統監督式模型完成多回看窗口與多週期預測評估、特徵壓縮消融與多週期聯合分位校準，並將最佳模型與前處理管線序列化匯出。

本階段直接消費 Phase 1 產出的 `features_targets.parquet` 與 `walk_forward_splits.json`（來自 `.planning/phases/01-data-pipeline/`），並在各 (lookback, horizon) 喞上運行系統性 Walk-Forward 實驗，產出特徵壓縮消 ablation 比較、多週期聯合 Pinball Loss 與分位校準結果，最後匯出可載入的模型與前處理管線成品供 Phase 5 即時推論複用。

本階段不含模型訓練之外的資料擷取（Phase 1 完成）、不含博弈最佳化（Phase 3）、不含視覺化與撰文交接包（Phase 4）、不含即時推論伺服器與介面（Phase 5）。
</domain>

<decisions>
## Implementation Decisions

- **模型選型:** Linear Regression、KNeighborsRegressor、MLPRegressor，全部以 scikit-learn 實作，固定 `random_state=20250101` 確保確定性（MODL-01）。
- **特徵壓縮:** 無壓縮（none）、PCA、PLS 三種模式，壓縮器僅在訓練折 fit、驗證折 transform，杜絕數據洩漏（MODL-02）。
- **目標欄位:** 使用 Phase 1 已定義的 `target_max_rate_H`（H ∈ {1,3,5,20}），僅對 `target_has_fill_H == 1` 的樣本訓練（D-05 契約繼承）。
- **Walk-Forward 複用:** 直接載入 Phase 1 `walk_forward_splits.json`，不重新切分，確保 Phase 2–4 與 Phase 1 切分口徑完全一致。
- **多週期聯合 Pinball Loss:** 對 4 個預測週期同時計算 pinball，並與單週期模型在 pinball 均值、分位／週期倒掛率、校準誤差上量化對照（MODL-03）。
- **模型匯出:** joblib 序列化，每個 (lookback, horizon) 喞匯出最佳模型 + 特徵欄位 + 訓練中位數，供 `load_and_predict` 無訓練推論（MODL-04）。
- **Training-Serving Parity:** 特徵建構與 Phase 5 即時推論共用 `build_symbol_features` 純函式，避免特徵口徑偏差。
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

- `.planning/PROJECT.md` — 專案雙軌目標、核心價值、全市場近 3 年資料區間與無掛單簿約束
- `.planning/REQUIREMENTS.md` — Phase 2 需求定義（MODL-01 ~ MODL-04）及下游 Phase 3–5 資料消費需求
- `.planning/ROADMAP.md` — Phase 2 成功準則與各階段依賴關係
- `.planning/phases/01-data-pipeline/01-CONTEXT.md` — Phase 1 數據契約（特徵欄位、目標欄位、Walk-Forward 切分、零洩漏契約）
- `.planning/phases/01-data-pipeline/01-03-PLAN.md` — Phase 1 特徵／目標／切分實作細節（供 Phase 2 消費）

**Reusable Reference Platform:**
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` — 既有免費報價與融資擷取模式（Phase 5 複用參考）
</canonical_refs>

<code_context>
## Existing Code Insights

### Phase 2 Assets Already Implemented (src/sbl_calc/modeling/)

- `models.py` — `CompressedRegressor` (Linear/KNN/MLP × none/pca/pls), `QuantileRegressorEnsemble`, `build_model` factory (MODL-01, MODL-02)
- `calibration.py` — `calibrate_single_horizon`, `calibrate_joint_horizon`, `apply_offsets`, `evaluate_calibration` (MODL-03)
- `experiment.py` — `run_experiment` Walk-Forward runner across all lookback × horizon × model × compression cells, scoring R²/MAE/pinball, joint pinball, crossing rate, calibration error (MODL-01~03)
- `export.py` — `train_and_export` (best-per-cell model bundle joblib), `load_and_predict` standalone inference (MODL-04)
- `baselines.py` — naive persistence, rolling historical quantile, target shuffling reference pinball losses (model validity)
- `metrics.py` — pinball_loss, multi_horizon_pinball_loss, quantile_crossing_rate, empirical_coverage, calibration_error, mean_calibration_error, r2_score, mae

### Tests Already Passing (tests/test_modeling_phase2.py)

7 tests pass covering pinball shapes, crossing rate, calibration, compression fit/predict, quantile ensemble monotone repair, calibration alignment, and end-to-end experiment + export parity.

### Phase 1 Inputs Consumed

- `data/processed/features_targets.parquet` — cleaned feature/target matrix
- `data/processed/walk_forward_splits.json` — deterministic Walk-Forward fold indices
- `src/sbl_calc/features/builder.py` — `build_symbol_features` shared by batch and Phase 5 inference
- `src/sbl_calc/splits/walk_forward.py` — `load_walk_forward_splits`, `WalkForwardFold`

### Integration Points

- Phase 2 產出的 `model_bundle.joblib` + `.manifest.json` 為 Phase 5 即時推論唯一輸入（不含訓練碼）
- Phase 2 實驗結果 JSON 為 Phase 4 模型有效性論證與跨週期關係視覺化的數據來源
</code_context>

<specifics>
## Specific Ideas

- 每個 (lookback, horizon) 喞以 pinball_q50 為模型選擇目標，輸出最佳 (base_model, compression) 組合。
- 特徵壓縮 ablation 比較需同時呈現效能（R²/MAE/pinball）與穩定度（跨折標準差），量化降維對不同模型與週期的影響。
- 多週期聯合 Pinball 與單週期模型的對照需在「分位／週期倒掛率」與「校準誤差」兩個維度上可量化比較。
- 匯出的模型 bundle 必須通過獨立推論測試驗證：載入 bundle 對單一個股特徵框架推論，輸出與訓練時相同配置下的可重現預測。
</specifics>

<deferred>
## Deferred Ideas

- 模型訓練之外的資料擷取（Phase 1 職責）
- 博弈最佳化與期望收益目標函數（Phase 3 職責）
- 數學推導、統計檢定與高品質圖表（Phase 4 職責）
- 本地伺服器與前端介面（Phase 5 職責，僅消費 Phase 2 匯出的模型 bundle）
</deferred>

---

*Phase: 02-supervised-modeling*
*Context gathered: 2026-12-05*