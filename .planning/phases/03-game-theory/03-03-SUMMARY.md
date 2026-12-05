# Wave 3 — GAME-01 + GAME-02: Walk-Forward 回測評估

## Phase / Plan
Phase: 03-game-theory | Plan: 03-03-PLAN.md | Wave: 3 | Requirement: GAME-01, GAME-02

## Status: COMPLETE

## Execution Results

**Walk-Forward 回測評估框架全部完成，博弈最佳化策略 vs 歷史均價 vs 固定分位三策略對比可運作，數據表已匯出，測試綠燈。**

### 實作模組
| 檔案 | 提供 |
|------|------|
| `src/game/backtest.py` | Walk-Forward 回測主入口：`run_backtest`、`BacktestResultSet`、`BacktestConfig` |
| `src/game/baselines.py` | 兩組基線：`HistoricalMeanBaseline`（歷史均價）、`FixedQuantileBaseline`（固定分位）、`build_baseline_rates` |
| `src/game/evaluation.py` | 評估指標：`compute_metrics`、`evaluate_strategy`、`compare_strategies`、`export_results`、`BacktestResult`、`StrategyComparison` |
| `tests/test_backtest.py` | 回測自動化測試：成交率範圍、策略對比、CSV 匯出、基線 ≤ t 無洩漏、Walk-Forward 煙霧測試 |
| `research/tables/backtest_results.csv` | 各 H 與策略的成交率與實現利息數據表（供 Phase 4 EVAL-03 交接包消費） |

### 回測設計
- **切分索引**: Phase 1 Walk-Forward 切分（11 folds，embargo_days=20），嚴格遵循 Zero-Leakage Contract（僅用 ≤ t 資訊做 t 時決策）
- **策略**:
  1. 博弈最佳化：r*(H) 來自 GAME-02 優化器，P(fill\|r,H) 來自 GAME-01 風險函數
  2. 歷史均價基線：回看窗口內加權平均費率
  3. 固定分位基線：回看窗口內指定分位點費率（預設 50%）
- **評估指標**: 成交率（fill rate = 成交次數 / 掛單次數）、實現利息（realized return = Σ(成交費率 × 成交股數) / 總出借股數）
- **獨立回測**: H ∈ {1, 3, 5, 20} 各自獨立執行

### 成品
- `src/game/backtest.py`, `src/game/baselines.py`, `src/game/evaluation.py`
- `tests/test_backtest.py`
- `research/tables/backtest_results.csv`

### 關鍵鏈結
- `src/game/backtest.py` → `src/game/optimizer.py`: 每個 fold 調用 `optimize_r(H)` 取得 r*(H)
- `src/game/backtest.py` → `src/game/hazard_rate.py`: 透過 `compute_fill_probability(r, H)` 評估 P(fill \| r, H)
- `src/game/baselines.py` → `src/game/evaluation.py`: 基線預測利率，`compute_metrics()` 計算成交率與實現利息
- `src/game/evaluation.py` → `research/tables/backtest_results.csv`: `export_results()` 寫入 CSV 數據表

### 驗證
- `pytest tests/test_backtest.py -v` → **8 passed**
- 完整測試套件 → **58 passed, 1 skipped**（含 Phase 1-2-3 所有測試）
- 成交率 ∈ [0, 1] ✅
- Walk-Forward 僅使用 ≤ t 資訊，無未來洩漏 ✅
- 三策略於相同 fold 上公平對比 ✅
- CSV 匯出包含各 H 與三種策略的成交率與實現利息 ✅

### 成功準則 (Success Criterion 3)
✅ 回測評估可清楚呈現博弈最佳化策略與單純跟隨歷史均價／固定分位策略在成交率與實現利息上的差異
