# Wave 1 — GAME-01: Hazard Rate 風險函數模型 (P(fill | r, H))

## Phase / Plan
Phase: 03-game-theory | Plan: 03-01-PLAN.md | Wave: 1 | Requirement: GAME-01

## Status: COMPLETE

## Execution Results

**跨週期風險函數模型 (Hazard Rate) 訓練、單約束投影與模型匯出全部完成，測試綠燈。**

### 實作模組
| 檔案 | 提供 |
|------|------|
| `src/game/hazard_rate.py` | 跨週期風險函數主入口：`compute_hazard_rates`、`compute_fill_probability`、`train_hazard_rate_model`、`save_hazard_rate_model`、`load_hazard_rate_model` |
| `src/game/monotonic_projection.py` | 跨週期單約束投影：`enforce_monotonicity`、`isotonic_project`、`MonotonicProjectionResult` |
| `src/game/fill_probability.py` | 掛單利率成交機率預測管線：`FillProbabilityPipeline`、`FillProbabilityResult`、`scan_rates`（批次 r 掃描） |
| `tests/test_hazard_rate.py` | 跨週期單約束、機率範圍 [0,1]、匯出/重載可重現、Walk-Forward 無洩漏 |
| `models/hazard_rate_model.pkl` | 已訓練風險函數模型與前處理管線序列化成品 |

### 訓練設定
- **資料來源**: Phase 1 `data/processed/features_targets.parquet` (38,640 列，5 個台股，2021-12-06 ~ 2025-11-28)
- **訓練切分**: Phase 1 Walk-Forward 切分索引（11 folds，embargo_days=20），訓練集為 `trade_date < last fold val_start` (2025-07-15)，共 34,880 列
- **特徵**: Phase 1 `list_feature_columns()`（87 列），缺失值以訓練集中位數填補（Training-Serving Parity）
- **目標**: `target_has_fill_H` (H ∈ {1, 3, 5, 20}) 二元標籤
- **模型**: per-horizon LogisticRegression（class_weight=balanced，random_state=20250101），輸入為 `[rate, features]`
- **危險率分解**: λ(h \| r) = 1 − (1 − P(fill \| r, h))^(1/h)，P(fill \| r, H) = 1 − ∏(1 − λ(h \| r))
- **單約束**: isotonic regression / 後處理投影（cumulative max）強制 P(fill \| r, H) 在 H 上單調遞增

### 填率結果 (訓練集)
| H | 樣本數 | 成交率 |
|---|--------|--------|
| 1 | 34,880 | 0.6736 |
| 3 | 34,880 | 0.7220 |
| 5 | 34,880 | 0.7265 |
| 20 | 34,880 | 0.7439 |

### 驗證
- `pytest tests/test_hazard_rate.py -v` → **6 passed**
- 完整測試套件 → 35 passed, 1 skipped (與 Phase 1-2 既有測試同步通過)
- 對任一測試 r 值，P(fill \| r, H) 在 H ∈ {1, 3, 5, 20} 上嚴格單調遞增 ✅
- `models/hazard_rate_model.pkl` 可匯出並可重新載入，推論輸出可重現 ✅
- P(fill \| r, H) 隨 r 單調遞減（利率越高成交機率越低）✅

### 成品
- `models/hazard_rate_model.pkl` — 已訓練風險函數模型（37.6 MB 級別）
- `src/game/hazard_rate.py`, `src/game/monotonic_projection.py`, `src/game/fill_probability.py`
- `tests/test_hazard_rate.py`

### 關鍵鏈結
- `src/game/hazard_rate.py` → `src/game/monotonic_projection.py`: 預測後呼叫 `enforce_monotonicity()` 進行跨週期校正
- `src/game/fill_probability.py` → `src/game/hazard_rate.py`: `predict()` 調用 `compute_fill_probability()` 產生 P(fill \| r, H)
- `src/game/hazard_rate.py` → `.planning/phases/02-supervised-modeling/`: 復用 Phase 1 特徵契約與 Phase 1 Walk-Forward 切分索引
- 供 Phase 3 GAME-02 期望收益目標函數、Phase 4 跨週期推導與 Phase 5 即時推論載入

## 成功準則 (Success Criterion 1)
✅ 跨週期風險函數 P(fill | r, H) 對任一 r 在 H ∈ {1, 3, 5, 20} 天嚴格滿足跨週期單約束
✅ 風險函數模型成品可序列化匯出，供 Phase 4 與 Phase 5 使用
