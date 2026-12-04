# Phase 1: 資料管線與特徵工程 - Context

**Gathered:** 2026-12-04
**Status:** Ready for planning

<domain>
## Phase Boundary

建立台股全市場近 3 年證交所公開借券成交資料與免費報價 API（融資餘額、股價、波動率）的擷取、清理、本地快取、嚴格時間對齊與多回看窗口（`5 / 20 / 60 / 120 / 240` 天）特徵工程管線，產出 `1 / 3 / 5 / 20` 天目標標籤與可重現的無洩漏 Walk-Forward 切分索引。

本階段僅負責資料擷取、品質驗證、特徵／標籤建構與時間切分基礎建設；模型訓練、分位校準、博弈演算法與前端介面分別屬於 Phase 2–5。

</domain>

<decisions>
## Implementation Decisions

使用者授權本階段所有實作細節由代理依量化實證嚴謹度自主定案，並明確要求核心底線：**必須能產出真實、穩定、可靠且對出借人有實質幫助的參考利率，嚴禁不穩定、不可靠或任何形式的資料造假／洩漏**。

### 標的篩選與日費率聚合口徑
- **D-01:** 涵蓋台股全市場（上市 TWSE 與上櫃 TPEx），以證交所／櫃買中心公開借券成交明細為唯一真實費率來源；資料表保留 `market`（TWSE/TPEx）與 `asset_type`（個股/ETF）標記，供後續分層評估，絕不合成或偽造無成交日費率。 — **Reversibility:** costly — 變更市場範圍或標的分類需重抓 3 年全市場原始資料並重跑下游所有模型與實驗表。
- **D-02:** 同日多筆借券成交不壓縮為單一數字，日聚合表同時保留：成交股數加權平均費率（`vwap_rate`）、當日最高／最低／中位數費率（`max_rate`, `min_rate`, `median_rate`）、高分位成交費率（如 `p75_rate`, `p90_rate`）、總成交股數（`total_shares`）與成交筆數（`trade_count`），真實刻畫雙向借券成交費率分佈。
- **D-03:** 建立強制性資料品質與真實性稽核閘門（Data Quality & Anti-Fake Gate）：檢查費率合理範圍（`0.01% ~ 20%`）、成交股數 `> 0`、日期對齊台灣交易日曆、極端離群值僅標記不靜默覆寫，並輸出各資料源之缺漏率與異常紀錄報告，確保每筆訓練樣本可追溯至原始公開快取。

### 未來 1 / 3 / 5 / 20 天目標標籤定義
- **D-04:** 針對每個預測週期 $H \in \{1, 3, 5, 20\}$ 個交易日，於交易日 $t$ 建立對應未來區間 $(t+1 \dots t+H)$ 的多組真實目標標籤：(a) `target_max_rate_H`（期間最高可成交費率）與 `target_vwap_rate_H`（期間股數加權平均費率），服務利率分位預測；(b) `target_has_fill_H`（期間是否有成交之 0/1 旗標）與 `target_total_shares_H`（期間總成交股數），服務 Phase 3 風險函數與成交機率建模。 — **Reversibility:** costly — 目標標籤定義直接鎖定 Phase 2 損失函數與 Phase 3 博弈目標函數的資料契約。
- **D-05:** 未來窗口 $(t+1 \dots t+H)$ 無任何借券成交的樣本，**嚴禁**以 `0%` 或前值假填補混入費率迴歸目標；一律標記 `target_has_fill_H = 0` 且費率目標維持 `NaN`（右設限／無成交事件），讓條件費率分佈與成交機率分開建模，防止模型學到虛假低利率或不穩定雜訊。

### 免費報價／融資 API、缺漏值與嚴格時間對齊
- **D-06:** 復用 `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` 的免費接口模式：個股日 K 棒優先採 Yahoo Finance Chart API（沿用 `.TW` / `.TWO` 標的解析規則），個股與大盤融資餘額採 FinMind 公開 API（`TaiwanStockMarginPurchaseShortSale`、`TaiwanStockTotalMarginPurchaseShortSale`），並保留證交所／櫃買中心公開資料作為備援與交叉核對，所有原始回應落盤快取以防限流與確保重現。
- **D-07:** 嚴格時間對齊與零未來資訊洩漏（Zero-Leakage Contract）：交易日 $t$ 的所有特徵僅允許使用 $\le t$ 收盤後已公開資訊（借券成交、OHLCV、波動率、融資餘額），與 $(t+1 \dots t+H)$ 目標標籤強制隔離；管線內建自動化洩漏檢核（確認特徵僅依賴歷史窗口、且任何縮放／標準化／填補統計量絕不在全樣本預先計算）。 — **Reversibility:** one-way — 一旦發生前視洩漏，所有回測與雙重論證結果皆失效。
- **D-08:** 歷史回看特徵（`5 / 20 / 60 / 120 / 240` 交易日）採無偽填補設計：借券端區分「最近一次有效成交費率（前值結轉）」與「距上次成交交易日數（`days_since_last_trade`）」及窗口內活躍度（有成交日比例、累計成交股數、費率分位與標準差）；股價端包含多窗口年化實現波動率（對數報酬標準差）、Parkinson／ATR 振幅與報酬率；融資端包含融資餘額變化率、與成交量比值及大盤融資環境指標。

### Walk-Forward 切分與本地快取格式
- **D-09:** Walk-Forward 時間切分以「擴展窗口（Expanding Window）」為主、同時保留「滑動窗口（Rolling Window）」可配置參數；每折訓練集與驗證／測試集之間強制插入 `embargo_days >= 20`（等於最大預測週期 $\max(H)$）的淨空期（Purge / Embargo Gap），徹底消除多日重疊標籤的跨折洩漏，並將切分索引以確定性檔案持久化供 Phase 2–4 共用。
- **D-10:** 本地原始快取支援按日期／標的增量抓取與斷點續傳；清理後主資料集、特徵矩陣與標籤表採 Parquet 格式儲存（搭配 JSON 品質與 schema 摘要），兼顧 3 年全市場資料的讀寫效率、型別一致性與可稽核性。

### the agent's Discretion
- 證交所／櫃買中心公開借券成交明細的具體 API 端點、請求節流間隔與重試策略，由 Phase 1 研究與實作階段實測確認後定案。
- Python 專案目錄結構、特徵欄位命名細節與套件選型（如 `pandas` / `pyarrow` / `numpy`）由規劃階段依本地環境決定。
- 活躍借券標的與冷門標的之流動性分層門檻（例如近 60 日最低有成交日數），依實際 3 年全市場 EDA 分佈統計決定，不憑空拍腦袋設定。

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project Specification & Roadmap
- `.planning/PROJECT.md` — 專案雙軌目標、核心價值、全市場近 3 年資料區間與無掛單簿等約束條件
- `.planning/REQUIREMENTS.md` — Phase 1 需求定義（DATA-01, DATA-02, DATA-03）及下游 Phase 2–5 資料消費需求
- `.planning/ROADMAP.md` — Phase 1 成功準則與各階段依賴關係

### Reusable Reference Platform
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` — 既有免費報價（Yahoo Finance Chart API `.TW`/`.TWO` 解析）與台股融資餘額（FinMind API）擷取、快取與錯誤處理模式

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` (`to_yahoo`, `resolve_yahoo`, `fetch_yahoo_chart`, `parse_bars`): 台股代號正規化（`.TW` / `.TWO`）與 Yahoo Finance 日 K 棒抓取邏輯可直接借鏡。
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` (`_load_tw_market_margin`, `_load_tw_stock_margin`): FinMind `TaiwanStockTotalMarginPurchaseShortSale` 與 `TaiwanStockMarginPurchaseShortSale` 的請求與解析邏輯可直接復用。
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` (`_http_json`, `_http_text`, `_cached`, `UpstreamError`): Python 標準庫輕量 HTTP 請求、TTL 正／負快取與明確錯誤降級模式。

### Established Patterns
- 本專案目錄目前為全新（Greenfield），僅包含 `.planning/` 與 `AGENTS.md`，無既有程式碼與 `.planning/codebase/` 地圖。
- 參考平台偏好低依賴、可離線降級且具清楚來源標示的資料存取層設計。

### Integration Points
- Phase 1 產出的 Parquet 資料集、特徵管線函式與 Walk-Forward 切分索引將直接作為 Phase 2（scikit-learn 多週期模型與分位校準）與 Phase 3（博弈成交機率與期望收益最佳化）的輸入契約。
- 特徵計算邏輯須設計為「研究批次計算」與「Phase 5 單一個股即時推論」可共用同一套純函式，避免 Training-Serving Skew（訓練與線上推論特徵口徑不一致）。

</code_context>

<specifics>
## Specific Ideas

- 使用者明確指出：「重點是要能確實給使用者有用的參考利率，而不是不穩定不可靠甚至作假」。
- 因此 Phase 1 必須把「資料真實性可追溯」、「無成交日不偽填補」、「嚴格零前視洩漏（含 20 日 Purge/Embargo）」與「訓練／推論特徵口徑一致」列為硬性驗收底線。

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope

</deferred>

---

*Phase: 01-data-pipeline*
*Context gathered: 2026-12-04*
