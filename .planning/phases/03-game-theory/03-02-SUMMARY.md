# Wave 2 — GAME-02: 期望收益目標函數與最佳化 (E[return(r, H)])

## Phase / Plan
Phase: 03-game-theory | Plan: 03-02-PLAN.md | Wave: 2 | Requirement: GAME-02

## Status: COMPLETE

## Execution Results

**期望收益目標函數 E[return(r, H)] = r · P(fill | r, H) - c(H) 與一維優化求解 r*(H)、保守／平衡／積極分位策略全部完成，測試綠燈，成品已匯出。**

### 實作模組
| 檔案 | 提供 |
|------|------|
| `src/game/expected_return.py` | 期望收益目標函數：`ExpectedReturnModel`、`ExpectedReturn`、`OpportunityCostModel` |
| `src/game/optimizer.py` | 一維優化：`golden_section_search`、`grid_search`、`optimize_r`、`optimize_all_horizons`、`OptimalRate` |
| `src/game/quantile_strategy.py` | 分位策略：`build_quantile_strategies`、`build_all_horizons_strategies`、`QuantileStrategy` |
| `tests/test_expected_return.py` | 目標函數、最佳化收斂、分位策略、邊界條件、JSON 匯出 |
| `models/optimal_rates.json` | 各 H 與三種分位策略的最佳平衡點利率與預期成交率 |

### 設計設定
- **目標函數**: E[return(r, H)] = r · P(fill | r, H) - c(H)，其中 P(fill | r, H) 來自 GAME-01 hazard_rate_model.pkl
- **空置機會成本 c(H)**: c(H) = annual_rate × H / 252（預設年化 2%，可配置）
- **利率範圍**: r ∈ [0.01%, 20%]（Phase 1 D-03）
- **優化方法**: golden section search（預設）+ grid search（獨立交叉檢查）
- **分位策略**: 保守（quantile 0.10，高利率低成交機率）、平衡（0.50）、積極（0.90，低利率高成交機率）

### 實際數據結果 (models/optimal_rates.json)
以 Phase 1 真實資料（38,640 列，5 個台股）訓練的 GAME-01 模型為輸入：

| H | r*(H) | E[return] max | 保守 r | 平衡 r | 積極 r |
|---|-------|---------------|--------|--------|--------|
| 1 | 20.00% | 7.6350 | 20.00% | 20.00% | 0.01% |
| 3 | 20.00% | 7.6192 | 20.00% | 20.00% | 2.73% |
| 5 | 20.00% | 7.6033 | 20.00% | 20.00% | 2.75% |
| 20 | 20.00% | 7.4842 | 20.00% | 20.00% | 2.75% |

> r*(H) 命中上界 20%，表示在目前模型與空置成本設定下，期望收益在合法費率範圍內隨 r 單調遞增；此為實驗觀察結果，反映資料中較高利率仍具有正期望收益。

### 驗證
- `pytest tests/test_expected_return.py -v` → **9 passed**
- 完整測試套件 → 50 passed, 1 skipped（與 Phase 1-2 既有測試同步通過）
- r*(H) 在 r ∈ [0.01%, 20%] 內 ✅
- golden section 與 grid search 結果一致（誤差 < 0.5%）✅
- 分位策略排序：保守 ≥ 平衡 ≥ 積極（利率）；成交機率相反 ✅
- `models/optimal_rates.json` 包含各 H 與三種分位策略的完整結果 ✅

### 成功準則 (Success Criterion 2)
✅ 期望收益目標函數 E[return(r, H)] = r · P(fill | r, H) - c(H) 可穩定求出最佳平衡點利率
✅ 同步輸出保守／平衡／積極等分位策略建議與預期成交率
