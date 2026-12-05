# Requirements: 股票出借利息計算機

**Defined:** 2026-12-04
**Core Value:** 以可驗證的實證研究（證明模型確實學到有效訊號、並從數學與視覺化釐清跨週期關係）為基礎，在雙向借券市場中為出借人找到「提高成交機率」與「最大化利息收益」的最佳平衡點，並落地為開箱即用的個股即時利率推論系統。

## v1 Requirements

### 資料管線與特徵工程

- [x] **DATA-01**: 建立台股全市場近 3 年證交所公開借券成交資料（費率、股數、日期等）擷取、清理與本地快取管線
- [x] **DATA-02**: 透過免費報價 API（復用 `投資決策平台` 資料接口模式）擷取對應個股之融資餘額、股價與波動率，並與借券成交資料完成嚴格時間對齊（無未來資訊洩漏）
- [x] **DATA-03**: 建構 `5 / 20 / 60 / 120 / 240` 天多回看窗口特徵與 `1 / 3 / 5 / 20` 天未來目標標籤，並支援嚴格 Walk-Forward 時間切分

### 監督式模型與多週期分位校準

- [ ] **MODL-01**: 以 `scikit-learn` 傳統監督式模型（Linear Regression、KNN、MLP 等）系統性評估 `5 / 20 / 60 / 120 / 240` 天回看窗口對 `1 / 3 / 5 / 20` 天預測週期的準確度與分位表現
- [ ] **MODL-02**: 比較特徵壓縮（如 PCA / PLS 等）前後的模型效能與穩定度，量化降維對不同模型與週期的影響
- [ ] **MODL-03**: 實作並驗證 `1 / 3 / 5 / 20` 天多週期聯合損失（Multi-Horizon Pinball Loss）與分位校準（Quantile Calibration）機制，對照單週期模型降低分位／週期倒掛（Crossing）與校準誤差
- [ ] **MODL-04**: 將最佳已訓練模型與特徵前處理管線序列化匯出，供系統端 v1 直接載入做即時推論

### 雙向借券博弈與最佳化演算法

- [ ] **GAME-01**: 從雙向借券（欲借方願付費率 vs 出借方保留費率）撮合視角，以跨週期風險函數（Hazard Rate）建模掛單利率 $r$ 於等待窗口 $H \in \{1, 3, 5, 20\}$ 天內的成交機率 $P(\text{fill} \mid r, H)$，滿足跨週期單調性
- [ ] **GAME-02**: 實作最大化考慮等待／空置機會成本之期望收益目標函數 $E[\text{return}(r, H)] = r \cdot P(\text{fill} \mid r, H) - c(H)$，求出「加強成交 × 最大化利益」的最佳平衡點，並輸出保守／平衡／積極等多檔位分位策略利率

### 雙重論證視覺化與撰文交接包

- [ ] **EVAL-01**: 產出「證明模型真的有學到東西」之實證圖表與檢定結果——嚴格 Walk-Forward 下對比 Naive Persistence、滾動歷史分位與 Target Shuffling；輸出 Lookback × Horizon Pinball Loss 改善率熱力圖、分位校準曲線／PIT 直方圖與特徵歸因（Permutation Importance / SHAP 及特徵壓縮前後對照）
- [ ] **EVAL-02**: 產出「說明 1 / 3 / 5 / 20 天週期關係」之數學推導與視覺化——包含生存機率期限結構、成交率 × 期望收益 Pareto 前緣、跨週期特徵權重遷移圖（Information Decay）與單／多週期交叉違規率對比圖
- [ ] **EVAL-03**: 比照 `投資決策平台` 的 `paper/` 結構整理完整交接包（結構化研究內文素材、實驗與消融數據表、整理好的圖表與圖說），並於 Discussion 明確記錄「全市場 3 年資料區間」與「無未成交委託簿」等研究限制，供外部具備寫作 skill 的 agent 直接撰文

### 本地即時推論操作系統 v1

- [ ] **SYST-01**: 復用 `C:\Users\ricky\OneDrive\文件\投資決策平台` 的本地伺服器架構、免費報價／融資資料接口與 UI/UX 設計風格，建立股票出借利息計算機操作介面
- [ ] **SYST-02**: 支援使用者輸入個股代號後，自動抓取最新借券／融資／股價資料、載入研究端已訓練模型執行即時推論（不含介面訓練功能），並清楚展示 `1 / 3 / 5 / 20` 天各週期與分位策略的推薦出借利率（詳細 UI 互動設計留待 `$gsd-discuss-phase` 定案）

## v2 Requirements

### 系統操作與監控

- **SYST-V2-01**: 多標的批次監控清單與推薦利率變動提醒
- **SYST-V2-02**: 介面內建自訂空置機會成本 $c(H)$ 與風險厭惡參數調整

### 模型維運

- **MODL-V2-01**: 定期自動化資料更新與離線重訓排程腳本

## Out of Scope

| Feature | Reason |
|---------|--------|
| 直接由本專案撰寫最終完稿文章 | 當前環境無對應寫作 skill，本專案僅負責整理結構化內文素材、實驗數據表與圖表交接包 |
| 系統端 v1 介面內建模型訓練功能 | 模型訓練由研究端離線完成，系統端 v1 專注於載入模型即時推論與策略展示 |
| 盤中未成交委託簿微結構建模 | 證交所公開借券資料僅含已成交費率與股數，無未成交掛單簿 |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| MODL-01 | Phase 2 | Pending |
| MODL-02 | Phase 2 | Pending |
| MODL-03 | Phase 2 | Pending |
| MODL-04 | Phase 2 | Pending |
| GAME-01 | Phase 3 | Pending |
| GAME-02 | Phase 3 | Pending |
| EVAL-01 | Phase 4 | Pending |
| EVAL-02 | Phase 4 | Pending |
| EVAL-03 | Phase 4 | Pending |
| SYST-01 | Phase 5 | Pending |
| SYST-02 | Phase 5 | Pending |

**Coverage:**
- v1 requirements: 14 total
- Mapped to phases: 14
- Unmapped: 0 ✓

---
*Requirements defined: 2026-12-04*
*Last updated: 2026-12-04 after roadmap creation*
