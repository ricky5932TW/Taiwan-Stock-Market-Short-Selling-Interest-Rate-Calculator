# Phase 4: 雙重論證視覺化與撰文交接包 - Context

**Gathered:** 2026-12-05
**Status:** Ready for planning

<domain>
## Phase Boundary

產出「證明模型真的有學到東西」與「說明 1 / 3 / 5 / 20 天週期關係」的數學推導、統計檢定與高品質圖表，並比照 `投資決策平台/paper/` 結構整理完整撰文交接包。

本階段僅負責實證驗證、數學推導、視覺化圖表產出與交接素材整理；不直接撰寫最終文章（由外部撰文 agent 接手）。輸入契約來自 Phase 2 的已訓練模型與前處理管線成品，以及 Phase 3 的跨週期風險函數與期望收益最佳化演算法。
</domain>

<decisions>
## Implementation Decisions

### 實證對照基線（EVAL-01）
- **D-04:** 模型有效性必須以嚴格 Walk-Forward 對比三組基線：(1) Naive Persistence（昨日費率=明日預測），(2) 滾動歷史分位（以歷史同窗口分位數當預測），(3) Target Shuffling（目標標籤隨機重排破壞時序結構，作為「無訊號」上限）。三組基線與候選模型於相同 Lookback × Horizon 格網上評估 Pinball Loss。
- **D-05:** 特徵歸因必須同時呈現「壓縮前」與「壓縮後」的 Permutation Importance / SHAP 對照，並以相同折數 Walk-Forward 計算，確保可直接比較降維對解釋性的影響。
- **D-06:** 校準曲線與 PIT（Probability Integral Transform）圖必須以 Walk-Forward Out-of-Fold 預測產生，禁止使用訓練內樣本預測，避免樂觀偏差。

### 跨週期關係推導（EVAL-02）
- **D-07:** 生存機率期限結構以 Phase 3 風險函數 $P(\text{fill} \mid r, H)$ 為基礎，推導 $S(H \mid r) = \prod_{h=1}^{H} (1 - \lambda(h \mid r))$ 與期限結構曲線於 $H \in \{1, 3, 5, 20\}$ 的單調性。
- **D-08:** 成交率 × 期望收益 Pareto 前緣以 Phase 3 目標函數 $E[\text{return}(r, H)] = r \cdot P(\text{fill} \mid r, H) - c(H)$ 於各 $H$ 上掃描 $r$ 所得點集構建，保守／平衡／積極三策略對應前緣上的不同點。
- **D-09:** 跨週期特徵權重遷移圖（Information Decay）以同一特徵在不同 Lookback 窗口對不同 Horizon 的 Permutation Importance / SHAP 權重隨 $H$ 的衰減趨勢呈現。
- **D-10:** 單／多週期交叉違規率對比以分位預測於 $H_1 \neq H_2$ 時的「分位倒掛」與「週期衝突」次數計量，證明多週期聯合校準（Phase 2 MODL-03）的必要性。

### 交接包結構（EVAL-03）
- **D-11:** 比照 `C:/Users/ricky/OneDrive/文件/投資決策平台/paper/` 結構組織：`sections/`（研究內文素材）、`tables/`（實驗與消融數據表）、`figures/`（圖表與圖說）、`discussion.md`（含限制聲明）。
- **D-12:** Discussion 必須明確記載兩項限制：(1) 全市場 3 年資料區間（證交所公開借券成交資料僅涵蓋近 3 年，無法覆蓋更長週期）；(2) 無未成交委託簿（僅有已成交費率與股數，無掛單簿微結構）。
- **D-13:** 不直接撰寫最終文章，僅供外部具備寫作 skill 的 agent 直接接手。
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Specification & Roadmap
- `.planning/PROJECT.md` — 專案雙軌目標、核心價值、全市場近 3 年資料區間與無掛單簿等約束條件
- `.planning/REQUIREMENTS.md` — Phase 4 需求定義（EVAL-01, EVAL-02, EVAL-03）
- `.planning/ROADMAP.md` — Phase 4 成功準則與依賴關係（Depends on: Phase 3）
- `.planning/STATE.md` — 專案狀態與進度

### Upstream Phase Artifacts (Inputs)
- `.planning/phases/02-supervised-modeling/` — Phase 2 已訓練模型與前處理管線成品（MODL-01 至 MODL-04）
- `.planning/phases/03-game-theory/` — Phase 3 跨週期風險函數與期望收益最佳化成品（GAME-01, GAME-02）

### Reusable Reference Platform
- `C:/Users/ricky/OneDrive/文件/投資決策平台/paper/` — 研究產物組織參考結構（sections/, tables/, figures/, discussion）
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` — 既有免費報價與融資資料抓取模式（供 Phase 5 復用，非 Phase 4 核心）
</canonical_refs>

<code_context>
## Existing Code Insights

### Integration Points
- Phase 4 實驗數據來源於 Phase 2 輸出的已訓練模型、前處理管線與 Walk-Forward 切分索引（D-09 in Phase 1 CONTEXT）。
- Phase 4 跨週期推導與視覺化依賴 Phase 3 輸出的 $P(\text{fill} \mid r, H)$ 風險函數與 $E[\text{return}(r, H)]$ 目標函數（GAME-01, GAME-02）。
- 圖表與交接包結構參考 `投資決策平台/paper/` 的 `sections/`、`tables/`、`figures/` 組織方式。

### Constraints
- 僅使用傳統統計與機器學習工具（scikit-learn, matplotlib/seaborn, numpy, pandas），保持與 Phase 1-3 輕量化棧一致。
- 不引入新的深度學習框架或商業付費資料源。
</code_context>

<specifics>
## Specific Ideas

- 研究 Discusion 必須同時作為「實證限制聲明」與「寫作 agent 的直接輸入」，避免外部 agent 需要回溯原始程式碼才能理解數據口徑。
- Pinball Loss 改善率熱力圖以 `(Baseline_Pinball - Model_Pinball) / Baseline_Pinball` 計算，正值表示模型優於基線，熱力圖橫軸為 Lookback 窗口，縱軸為 Horizon 天數。
- 特徵歸因壓縮前後對照必須以相同 Walk-Forward 折數與相同隨機種子計算，確保對照公平。
</specifics>

<deferred>
## Deferred Ideas

- Phase 4 不負責最終文章撰寫（Handoff Boundary，見 PROJECT.md 約束）。
- Phase 4 不負責模型重新訓練（System v1 Boundary，僅載入 Phase 2 已匯出模型做推論驗證）。
</deferred>

---
*Phase: 04-evaluation-visualization*
*Context gathered: 2026-12-05*