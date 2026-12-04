# 股票出借利息計算機

## What This Is

這是一個結合「台股雙向借券最佳出借利率量化研究」與「本地即時推論操作系統」的雙軌專案。研究端以證交所公開借券成交資料及免費報價 API（融資餘額、股價與波動率）為基礎，運用傳統機器學習（scikit-learn）與博弈論觀點，評估多回看天期與多預測週期的最佳掛單利率與分位校準方法，並產出完整的內文素材與圖表交接包供其他 agent 撰文；系統端 v1 則復用既有 `投資決策平台` 的 UI/UX 與資料接口，讓使用者輸入個股後自動撈取資料並載入已訓練模型，即時產出不同週期與分位策略的推薦出借利率。

## Core Value

以可驗證的實證研究（證明模型確實學到有效訊號、並從數學與視覺化釐清跨週期關係）為基礎，在雙向借券市場中為出借人找到「提高成交機率」與「最大化利息收益」的最佳平衡點，並落地為開箱即用的個股即時利率推論系統。

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] 建立台股全市場近 3 年之證交所借券成交資料與免費報價 API（融資餘額、股價、波動率）擷取、對齊與特徵工程管線，並在研究 Discussion 中明確記錄 3 年資料區間與無未成交委託簿等限制
- [ ] 使用傳統監督式機器學習（scikit-learn：Linear Regression、KNN、MLP 等）於多組回看窗口（5 / 20 / 60 / 120 / 240 天）預測多組未來週期（1 / 3 / 5 / 20 天）最佳利率，並系統性評估特徵壓縮（如 PCA / PLS 等）前後的表現差異
- [ ] 提出並驗證 1 / 3 / 5 / 20 天多週期聯合損失（Multi-Horizon Pinball Loss）與分位校準（Quantile Calibration）機制，對照單週期模型驗證其校準度與防倒掛優勢
- [ ] 從雙向借券市場（欲借方願付費率 vs 出借方保留費率）的博弈視角，建立通用且合乎目標的目標函數（最大化考慮等待／空置機會成本之期望收益 $E[\text{return}(r, H)] = r \cdot P(\text{fill} \mid r, H) - c(H)$，並以跨週期風險函數連結 $P(\text{fill} \mid r, H)$），求出「加強成交 × 最大化利益」的最佳平衡點與多檔位分位策略
- [ ] 設計並產出雙重論證視覺化與數學分析：(1) 證明模型真的有學到東西（嚴格 Walk-Forward 對比 Naive Persistence / 滾動分位 / Target Shuffling、Pinball Loss 改善率熱力圖、校準曲線／PIT 圖、特徵歸因）；(2) 說明 1 / 3 / 5 / 20 天週期之間的關係（生存機率期限結構、成交率×期望收益 Pareto 前緣、跨週期特徵權重遷移圖、單／多週期交叉違規率對比）
- [ ] 整理完整研究交接包（結構化研究內文素材、方法論、實驗與消融數據表、整理好的圖表與圖說），供具備寫作 skill 的其他 agent 直接撰寫文章
- [ ] 復用 `C:\Users\ricky\OneDrive\文件\投資決策平台` 的 UI/UX 設計與資料接口模式，開發系統端 v1 操作介面：使用者輸入個股後自動抓取最新資料、載入已訓練模型進行即時推論，展示 1 / 3 / 5 / 20 天各週期與分位策略的推薦出借利率（介面與互動細節於 discuss 階段定案）

### Out of Scope

- 直接由本專案撰寫最終完稿文章 — 當前環境未配置對應寫作 skill，本專案僅負責寫好內文素材、整理圖表並做好交接
- 系統端 v1 介面內建模型訓練功能 — 模型訓練由研究端離線完成並匯出模型成品，系統端 v1 專注於載入已訓練模型做即時推論與策略展示
- 盤中委託簿微結構建模 — 證交所公開資料僅提供成交費率與成交股數，不含未成交掛單簿，屬於公開資料結構限制

## Context

- **雙軌結構**：專案分為 Research（資料擷取、模型實驗、博弈最佳化、數學與視覺化論證、交接素材整理）與 System v1（本地即時推論與策略展示介面）。
- **既有可復用資源**：`C:\Users\ricky\OneDrive\文件\投資決策平台` 已具備 Python 3.12 標準函式庫本地伺服器架構（`server.py`）、前端看盤與分析介面、台股報價／融資資料抓取流程，以及 `paper/`、`paper_volatility_entry/` 的研究產物組織方式，可作為本專案系統端與研究交接包的直接參考。
- **市場機制背景**：台股雙向借券由「欲借方（需求端）」與「出借方（供給端）」透過費率撮合；出借人掛單利率過高會導致空置不成交，過低則損失潛在利息，且等待天數（1 / 3 / 5 / 20 天）會顯著改變成交機率與最佳掛單區間。
- **後續細化節點**：系統操作介面的詳細設計與互動流程將於後續 `$gsd-discuss-phase` 階段由使用者補充定案。

## Constraints

- **Data Scope**: 台股全市場、近 3 年歷史區間；僅依賴證交所公開借券成交資料與免費報價 API（融資餘額、股價波動率） — 確保資料免費可取得，並於研究 Discussion 說明 3 年長度與資料口徑限制
- **Modeling Scope**: 傳統監督式機器學習（scikit-learn：Linear Regression、KNN、MLP 等），評估 5 / 20 / 60 / 120 / 240 天回看窗口與 1 / 3 / 5 / 20 天預測週期，並納入特徵壓縮與多週期分位校準 — 兼顧可解釋性、實證對照與輕量推論
- **Architecture Reuse**: 系統端 v1 復用 `C:\Users\ricky\OneDrive\文件\投資決策平台` 的 UI/UX 風格與資料接口 — 加速開發並維持一致的個人工具操作體驗
- **System v1 Boundary**: 系統端僅載入研究階段訓練好的模型執行即時推論，不含介面端訓練功能 — 避免 v1 過度膨脹
- **Handoff Boundary**: 僅產出整理完備的研究內文素材與圖表交接包，不直接撰寫文章 — 配合外部撰文 agent 與寫作 skill 分工

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| 研究資料鎖定台股全市場近 3 年歷史區間 | 兼顧全市場樣本覆蓋度與公開資料抓取可行性；區間長度與無掛單簿等限制統一於研究 Discussion 說明 | — Pending |
| 雙向借券博弈目標函數採「最大化考慮等待／空置機會成本之期望收益」並搭配跨週期風險函數（Hazard Rate）建模成交機率 | 通用且直接反映欲借方願付費率與出借方保留費率之撮合權衡，能自然導出保守／平衡／積極分位策略與跨週期單調關係 | — Pending |
| 研究端輸出結構化內文素材、實驗數據表與圖表交接包，不直接撰文 | 當前無寫作 skill，將實證內容與視覺化完整整理後交接給撰文 agent 最有效率 | — Pending |
| 系統端 v1 採「離線訓練、線上載入模型即時推論」並復用 `投資決策平台` UI/UX 與接口 | 控制 v1 範圍、確保操作流暢，介面細節留待 discuss 階段展開 | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `$gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `$gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-12-04 after initialization*