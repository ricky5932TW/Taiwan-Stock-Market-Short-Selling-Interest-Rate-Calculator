# Roadmap: 股票出借利息計算機

## Overview

本專案採「實證研究先行、系統推論落地」的五階段路線：先建立台股全市場近 3 年證交所借券成交與免費報價／融資特徵管線，再以 scikit-learn 傳統模型完成多回看窗口與多週期聯合分位校準實驗並匯出模型，接著以雙向借券博弈視角建立跨週期風險函數成交機率與期望收益最佳化演算法，隨後產出「模型確實學到訊號」與「跨週期關係」的雙重論證視覺化與撰文交接包，最後復用 `投資決策平台` 的架構與 UI/UX 落地為開箱即用的個股即時利率推論系統 v1。

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: 資料管線與特徵工程** - 建立台股全市場近 3 年借券成交、融資餘額、股價波動率擷取與無洩漏 Walk-Forward 特徵管線
- [x] **Phase 2: 監督式模型與多週期分位校準** - 完成多回看窗口×多預測週期 scikit-learn 基準、特徵壓縮比較、多週期聯合 Pinball Loss 分位校準與模型匯出
- [x] **Phase 3: 雙向借券博弈與最佳利率演算法** - 建立跨週期風險函數成交機率模型與空置成本期望收益最佳化，產出分位策略利率
- [ ] **Phase 4: 雙重論證視覺化與撰文交接包** - 產出模型有效性與跨週期關係之數學／視覺化實證，並整理完整研究交接包
- [x] **Phase 5: 本地即時推論操作系統 v1** - 復用 `投資決策平台` UI/UX 與接口，建立輸入個股即可即時推論各週期與分位策略利率之本地系統

## Phase Details

### Phase 1: 資料管線與特徵工程
**Goal**: 建立台股全市場近 3 年證交所借券成交資料與免費報價 API（融資餘額、股價、波動率）擷取、清理、嚴格時間對齊與多回看窗口特徵／Walk-Forward 切分管線。
**Depends on**: Nothing (first phase)
**Requirements**: [DATA-01, DATA-02, DATA-03]
**Success Criteria** (what must be TRUE):
  1. 可重複執行腳本擷取並本地快取台股全市場近 3 年證交所公開借券成交資料（含費率、股數、日期）且具備缺漏與異常檢查紀錄
  2. 可透過免費報價 API（復用 `投資決策平台` 接口模式）取得對應個股融資餘額、股價與波動率，並完成嚴格時間對齊且通過無未來資訊洩漏檢查
  3. 可產出 `5 / 20 / 60 / 120 / 240` 天回看特徵與 `1 / 3 / 5 / 20` 天目標標籤資料集，並提供可重現的 Walk-Forward 時間切分索引
**Plans**: 4/4 plans executed

Plans:
**Wave 1**
- [x] 01-01-PLAN.md — 驗證 PyPI 套件、初始化 `.venv` 與原子快取，並打通 `2330` 端到端 Tracer 切片

**Wave 2** *(blocked on Wave 1 completion)*
- [x] 01-02-PLAN.md — 擴展全市場 TWSE/TPEx 3 年借券與 Yahoo/FinMind 免費報價融資續傳擷取，並實作資料品質與防造假稽核閘門

**Wave 3** *(blocked on Wave 2 completion)*
- [x] 01-03-PLAN.md — 完成 5/20/60/120/240 天共用純函式特徵、1/3/5/20 天右設限目標、自動化零洩漏稽核、20 日淨空期 Walk-Forward 切分與全市場 CLI 管線

**Wave 4 (Gap Closure)** *(blocked on Wave 3 completion)*
- [x] 01-04-PLAN.md — 修復即時測試失敗（G-01-1）：TWSE 307 重導向處理、TPEx 非 JSON 回應驗證、指數退避抖動、熔斷器

### Phase 2: 監督式模型與多週期分位校準
**Goal**: 以 scikit-learn 傳統監督式模型完成多回看窗口與多週期預測評估、特徵壓縮消融與多週期聯合分位校準，並將最佳模型與前處理管線序列化匯出。
**Depends on**: Phase 1
**Requirements**: [MODL-01, MODL-02, MODL-03, MODL-04]
**Success Criteria** (what must be TRUE):
  1. 完成 Linear Regression、KNN、MLP 等傳統模型於 `5 / 20 / 60 / 120 / 240` 天回看 × `1 / 3 / 5 / 20` 天預測週期的系統性 Walk-Forward 實驗紀錄
  2. 產出特徵壓縮（如 PCA / PLS 等）前後的效能與穩定度消融比較結果
  3. 實作 `1 / 3 / 5 / 20` 天多週期聯合 Pinball Loss 與分位校準機制，且在分位／週期倒掛率與校準誤差上可與單週期模型直接量化對照
  4. 匯出完整可載入的已訓練模型與前處理管線成品，並以獨立推論測試驗證可重現輸出
**Plans**: 4/4 plans executed

Plans:
**Wave 1** (MODL-01 — Walk-Forward experiments)
- [x] 02-01-PLAN.md — Walk-Forward Linear/KNN/MLP × lookback/horizon

**Wave 2** *(MODL-02 — Feature compression ablation)*
- [x] 02-02-PLAN.md — Feature compression ablation (none/PCA/PLS)

**Wave 3** *(MODL-03 — Multi-horizon joint Pinball Loss + quantile calibration)*
- [x] 02-03-PLAN.md — Multi-horizon joint Pinball Loss + quantile calibration

**Wave 4** *(MODL-04 — Model bundle export + inference parity)*
- [x] 02-04-PLAN.md — Model bundle export + standalone inference parity

### Phase 3: 雙向借券博弈與最佳利率演算法
**Goal**: 從雙向借券撮合視角建立跨週期風險函數成交機率模型與考慮空置機會成本之期望收益最佳化演算法，求出「加強成交 × 最大化利益」最佳平衡點與多檔位分位策略。
**Depends on**: Phase 2
**Requirements**: [GAME-01, GAME-02]
**Success Criteria** (what must be TRUE):
  1. 跨週期風險函數（Hazard Rate）模型對任一掛單利率 $r$ 輸出的成交機率 $P(\\text{fill} \\mid r, H)$ 在 $H \\in \\{1, 3, 5, 20\\}$ 天嚴格滿足跨週期單調性
  2. 期望收益目標函數 $E[\\text{return}(r, H)] = r \\cdot P(\\text{fill} \\mid r, H) - c(H)$ 可穩定求出最佳平衡點利率，並同步輸出保守／平衡／積極等分位策略建議與預期成交率
  3. 回測評估可清楚呈現博弈最佳化策略與單純跟隨歷史均價／固定分位策略在成交率與實現利息上的差異
**Plans**: 3/3 executed

Plans:
**Wave 1** *(GAME-01 — Hazard Rate 風險函數模型)*
- [ ] 03-01-PLAN.md — 跨週期風險函數模型：P(fill \| r, H) 單約束建模、isotonic regression 投影、模型匯出

**Wave 2** *(GAME-02 — 期望收益最佳化，blocked on Wave 1)*
- [ ] 03-02-PLAN.md — 期望收益目標函數 E[return(r, H)] = r · P(fill \| r, H) - c(H)、一維優化求解 r*(H)、保守／平衡／積極分位策略

**Wave 3** *(GAME-01 + GAME-02，blocked on Wave 2)*
- [ ] 03-03-PLAN.md — Walk-Forward 回測評估：博弈最佳化 vs 歷史均價 vs 固定分位，成交率與實現利息對比

### Phase 4: 雙重論證視覺化與撰文交接包
**Goal**: 產出「證明模型真的有學到東西」與「說明 1 / 3 / 5 / 20 天週期關係」的數學推導、統計檢定與高品質圖表，並比照 `投資決策平台/paper/` 結構整理完整撰文交接包。
**Depends on**: Phase 3
**Requirements**: [EVAL-01, EVAL-02, EVAL-03]
**Success Criteria** (what must be TRUE):
  1. 完成「模型有效性」實證套件：嚴格 Walk-Forward 對比 Naive Persistence、滾動歷史分位與 Target Shuffling，並產出 Lookback × Horizon Pinball Loss 改善率熱力圖、校準曲線／PIT 圖與特徵歸因（含壓縮前後對照）
  2. 完成「跨週期關係」數學推導與視覺化套件：生存機率期限結構、成交率 × 期望收益 Pareto 前緣、跨週期特徵權重遷移圖（Information Decay）與單／多週期交叉違規率對比圖
  3. 產出結構化交接資料夾（研究內文素材、實驗與消融數據表、整理好的圖表與圖說、以及明確記載「全市場 3 年資料區間」與「無未成交委託簿」限制的 Discussion 段落），可供外部撰文 agent 直接接手
**Plans**: 3/3 plans executed

Plans:
**Wave 1** (EVAL-01 — Model Validity Empirical Suite)
- [x] 04-01-PLAN.md — Model Validity Empirical Suite (Walk-Forward vs baselines, Pinball loss heatmap, calibration/PIT, feature attribution)

**Wave 2** *(EVAL-02 — Cross-Horizon Math & Viz, blocked on Wave 1)*
- [x] 04-02-PLAN.md — Cross-Horizon Math & Viz (survival term structure, Pareto frontier, Information Decay, cross-horizon violation)

**Wave 3** *(EVAL-03 — Structured Handoff Package, blocked on Wave 1+2)*
- [x] 04-03-PLAN.md — Structured Handoff Package (sections/, tables/, figures/, discussion.md, mirrors 投資決策平台/paper/)

### Phase 5: 本地即時推論操作系統 v1
**Goal**: 復用 `C:\Users\ricky\OneDrive\文件\投資決策平台` 的本地伺服器架構、免費報價／融資接口與 UI/UX 設計，建立輸入個股即可即時推論並展示各週期與分位策略推薦出借利率的操作系統 v1。
**Depends on**: Phase 2, Phase 3
**Requirements**: [SYST-01, SYST-02]
**UI hint**: yes
**Success Criteria** (what must be TRUE):
  1. 本地伺服器與前端介面可一鍵啟動，視覺與操作體驗延續 `投資決策平台` 風格，並復用既有報價／融資抓取與錯誤降級機制
  2. 使用者輸入任一台股代號後，系統自動抓取最新借券／融資／股價資料、載入已訓練模型即時推論，並清楚展示 `1 / 3 / 5 / 20` 天各週期與保守／平衡／積極等分位策略推薦利率與預期成交率
  3. 介面不包含模型訓練功能，對資料缺漏或非借券活躍標的提供明確狀態提示（UI 細節於 `$gsd-discuss-phase 5` 定案）
**Plans**: 3/3 plans executed

Plans:
**Wave 1** (SYST-01 — Local server + frontend + one-click start + data fetch)
- [x] 05-01-PLAN.md — Local server (`server.py`), frontend (`site/public/`), `start.bat`, SBL/margin/price fetch with error degradation

**Wave 2** *(SYST-02 — Model loading + real-time inference, blocked on Wave 1)*
- [x] 05-02-PLAN.md — Phase 2–3 pre-trained model loading, real-time 1/3/5/20 horizon & conservative/balanced/aggressive quantile strategy inference

**Wave 3** *(SYST-01 + SYST-02 — Status prompts + e2e tests, blocked on Wave 1+2)*
- [x] 05-03-PLAN.md — Missing-data / non-SBL-active status prompts, offline e2e test suite (`tests/test_inference_e2e.py`), no-training boundary verification

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. 資料管線與特徵工程 | 4/4 | Complete | 2026-12-05 |
| 2. 監督式模型與多週期分位校準 | 4/4 | Complete | 2026-12-05 |
| 3. 雙向借券博弈與最佳利率演算法 | 3/3 | Complete | 2026-12-06 |
| 4. 雙重論證視覺化與撰文交接包 | 3/3 | Complete | 2026-12-06 |
| 5. 本地即時推論操作系統 v1 | 3/3 | Complete | 2026-12-06 |
