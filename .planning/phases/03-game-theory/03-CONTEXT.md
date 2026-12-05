# Phase 3: 雙向借券博弈與最佳利率演算法 - Context

**Gathered:** 2026-12-05
**Status:** Ready for planning

<domain>
## Phase Boundary

從雙向借券撮合視角建立跨週期風險函數成交機率模型與考慮空置機會成本之期望收益最佳化演算法，求出「加強成交 × 最大化利益」最佳平衡點與多檔位分位策略。

本階段輸入契約來自 Phase 1 的特徵與目標標籤 Parquet 資料集（含 `target_has_fill_H` 與零成交右設限標記）以及 Phase 2 的已訓練模型與前處理管線成品。本階段僅負責博弈模型建構、期望收益最佳化、分位策略產出與回測評估；不負責模型重新訓練（Phase 2 職責）與前端介面（Phase 5 職責）。
</domain>

<decisions>
## Implementation Decisions

### 跨週期風險函數（Hazard Rate）模型（GAME-01）
- **G-01:** 採用條件成交機率建模：$P(\text{fill} \mid r, H)$ 為掛單利率 $r$ 在等待窗口 $H \in \{1, 3, 5, 20\}$ 天內成交的機率。以 Phase 1 產出的 `target_has_fill_H` 作為二元目標，以 Phase 2 特徵管線輸出的特徵作為輸入。
- **G-02:** 嚴格跨週期單約束：對任一 $r$，$P(\text{fill} \mid r, H_1) \le P(\text{fill} \mid r, H_2)$ 當 $H_1 < H_2$（等待窗口越長，成交機率越高）。透過單調約束回歸或 isotonic regression 實作，並在預測後執行單調性投影校正。
- **G-03:** 風險函數以 Hazard Rate 形式表達：$\lambda(h \mid r)$ 為第 $h$ 天的條件成交危險率，$P(\text{fill} \mid r, H) = 1 - \prod_{h=1}^{H} (1 - \lambda(h \mid r))$。
- **Reversibility:** costly — 單約束與 hazard rate 參數化直接鎖定 Phase 3 目標函數與 Phase 4 跨週期推導的數學契約。

### 期望收益目標函數與最佳化（GAME-02）
- **G-04:** 目標函數 $E[\text{return}(r, H)] = r \cdot P(\text{fill} \mid r, H) - c(H)$，其中 $c(H)$ 為空置機會成本（等待 $H$ 天的機會成本，可從融資餘額／無風險利率推導）。
- **G-05:** 最佳平衡點利率 $r^*(H) = \arg\max_r E[\text{return}(r, H)]$，透過一維優化（golden section search 或 grid search）求解，需在 $r \in [0.01\%, 20\%]$ 範圍內穩定收斂。
- **G-06:** 分位策略建議：保守（低分位成交機率，較高利率）、平衡（中位數）、積極（高分位成交機率，較低利率），各輸出推薦利率與預期成交率。
- **Reversibility:** costly — 目標函數形式與空置成本 $c(H)$ 定義直接影響 Phase 5 即時推論的推薦利率輸出。

### 回測評估
- **G-07:** 回測採 Phase 1 Walk-Forward 切分索引（embargo_days >= 20），比較博弈最佳化策略與兩組基線：(1) 跟隨歷史均價，(2) 固定分位策略。
- **G-08:** 評估指標為成交率與實現利息，須清楚呈現博弈策略與基線的差異。
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Specification & Roadmap
- `.planning/PROJECT.md` — 專案雙軌目標、核心價值、全市場近 3 年資料區間與無掛單簿等約束條件
- `.planning/REQUIREMENTS.md` — Phase 3 需求定義（GAME-01, GAME-02）
- `.planning/ROADMAP.md` — Phase 3 成功準則與依賴關係（Depends on: Phase 2）
- `.planning/STATE.md` — 專案狀態與進度

### Upstream Phase Artifacts (Inputs)
- `.planning/phases/01-data-pipeline/` — Phase 1 特徵與目標標籤 Parquet 資料集，含 Walk-Forward 切分索引（D-09）
- `.planning/phases/02-supervised-modeling/` — Phase 2 已訓練模型與前處理管線成品（MODL-01 至 MODL-04）

### Reusable Reference Platform
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` — 既有免費報價與融資資料抓取模式（供 Phase 5 復用，非 Phase 3 核心）
</canonical_refs>

<code_context>
## Existing Code Insights

### Integration Points
- Phase 3 輸入：Phase 1 Parquet 特徵/目標標籤（`target_has_fill_H` 右設限二元標籤）、Phase 1 Walk-Forward 切分索引。
- Phase 3 輸出：跨週期風險函數 $P(\text{fill} \mid r, H)$ 模型成品、期望收益最佳化演算法、分位策略利率、回測評估結果。
- Phase 4 依賴 Phase 3 輸出的風險函數與目標函數作為跨週期關係推導的基礎（D-07, D-08）。

### Constraints
- 僅使用傳統監督式機器學習（scikit-learn）與統計方法，保持與 Phase 1-2 輕量化棧一致。
- 不引入深度學習框架或商業付費資料源。
- 訓練／推論特徵口徑須與 Phase 1-2 一致，避免 Training-Serving Skew。
</code_context>

<specifics>
## Specific Ideas

- 風險函數模型可先以 Logistic Regression / Gradient Boosting 作為基線，再以 isotonic regression 強制跨週期單約束。
- 空置機會成本 $c(H)$ 可參考無風險利率（如台灣銀行牌告利率）或融資成本作為參數，供 Phase 5 UI 調整。
- 分位策略對應：保守 = 高 $r$（較低成交機率、較高單筆利息）、積極 = 低 $r$（較高成交機率、較低單筆利息）、平衡 = 介於兩者間。
- 回測需以 walk-forward OOF 預測避免未來資訊洩漏。
</specifics>

<deferred>
## Deferred Ideas

- Phase 3 不負責模型重新訓練（System v1 Boundary，僅載入 Phase 2 已匯出模型做即時推論參考）。
- Phase 3 不負責前端介面（Phase 5 職責）。
</deferred>

---
*Phase: 03-game-theory*
*Context gathered: 2026-12-05*