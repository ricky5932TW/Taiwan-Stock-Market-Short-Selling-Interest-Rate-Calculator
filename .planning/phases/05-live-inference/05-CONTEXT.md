# Phase 5: 本地即時推論操作系統 v1 - Context

**Gathered:** 2026-12-05
**Status:** Ready for planning

<domain>
## Phase Boundary

復用 `C:/Users/ricky/OneDrive/文件/投資決策平台` 的本地伺服器架構、免費報價／融資接口與 UI/UX 設計，建立輸入個股即可即時推論並展示各週期與分位策略推薦出借利率的操作系統 v1。

本階段僅負責系統端 v1 的本地伺服器、前端介面、資料抓取與降級、已訓練模型載入與即時推論、分位策略推薦利率展示。模型訓練、特徵工程、博弈演算法分別屬於 Phase 1–3，不於本階段介面內建訓練功能。

<domain>

<decisions>
## Implementation Decisions

### 架構復用邊界
- **D-01:** 復用 `投資決策平台/server.py` 的本地伺服器架構（`ThreadingHTTPServer` + `SimpleHTTPRequestHandler`）、TTL 記憶體快取、`_http_json` / `_http_text` 標準庫 HTTP、429/5xx 重試與 `UpstreamError` 錯誤降級模式；前端介面延續 `投資決策平台/site/public` 的視覺風格與互動體驗。 — **Reversibility:** costly — 變更伺服器框架或前端技術棧需重構整個系統端 v1。
- **D-02:** 系統端 v1 **僅載入研究階段訓練好的模型與前處理管線**（由 Phase 2–3 匯出的 scikit-learn 序列化成品），執行即時推論；介面不包含模型訓練功能，避免 v1 過度膨脹。 — **Reversibility:** one-way — 訓練功能一旦納入介面，範圍即從推論系統擴展為端到端 ML 平台，超出 Phase 5 v1 邊界。
- **D-03:** 報價／融資抓取復用 Phase 1 的 `sbl_calc` 資料管線與 `投資決策平台/server.py` 的 FinMind／Yahoo 接口模式，對資料缺漏或非借券活躍標的提供明確狀態提示（非偽填補、非隱性降級）。 — **Reversibility:** costly — 變更資料來源會影響推論準確性與狀態提示邏輯。

### 推論契約與特徵口徑
- **D-04:** 推論特徵與 Phase 1 特徵建構使用同一套純函式（`build_symbol_features` / `attach_horizon_targets`），避免 Training-Serving Skew；特徵嚴格僅使用 `<= t` 歷史資訊，無未來洩漏。 — **Reversibility:** costly — 特徵口徑不一致會導致推論結果與訓練期表現不符。
- **D-05:** 推論輸出為 `1 / 3 / 5 / 20` 天各週期與保守／平衡／積極等分位策略推薦利率與預期成交率；分位策略由 Phase 3 的期望收益最佳化演算法決定。 — **Reversibility:** costly — 分位定義與最佳化目標直接鎖定推論輸出契約。

### UI/UX 與狀態提示
- **D-06:** 一鍵啟動（單一啟動腳本啟動本地伺服器與前端），視覺與操作體驗延續 `投資決策平台` 風格；對資料缺漏或非借券活躍標的提供明確狀態提示（詳細 UI 互動細節於 `$gsd-discuss-phase 5` 定案）。 — **Reversibility:** costly — 介面設計變更需重新驗證使用者操作流程。

### 依賴前提
- **D-07:** Phase 2 已匯出完整可載入的已訓練模型與特徵前處理管線成品（MODL-04）；Phase 3 已產出分位策略利率演算法（GAME-02）。Phase 5 依賴這兩個階段的輸出作為推論輸入。 — **Reversibility:** one-way — 若 Phase 2–3 成品契約變更，Phase 5 推論介面需同步調整。

<decisions>

<canonical_refs>
## Canonical References

### Project Specification & Roadmap
- `.planning/PROJECT.md` — 專案雙軌目標、核心價值、系統端 v1 復用 `投資決策平台` UI/UX 與接口的約束條件
- `.planning/REQUIREMENTS.md` — Phase 5 需求定義（SYST-01, SYST-02）
- `.planning/ROADMAP.md` — Phase 5 成功準則與依賴關係（依賴 Phase 2, Phase 3）

### Reusable Reference Platform
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` — 既有本地伺服器架構、免費報價（Yahoo Finance Chart API）與台股融資餘額（FinMind API）擷取、快取與錯誤處理模式
- `C:/Users/ricky/OneDrive/文件/投資決策平台/site/public/` — 既有前端介面 UI/UX 設計風格

### Existing Codebase (本專案)
- `src/sbl_calc/config.py` — `PipelineConfig` dataclass (`lookback_windows`, `horizons`, `embargo_days`, rate bounds)
- `src/sbl_calc/cache.py` — Atomic JSON/Parquet I/O，`atomic_write_json`, `read_json`, `atomic_write_parquet`, `CacheCheckpointLedger`
- `src/sbl_calc/data/sbl_fetcher.py` — TWSE SBL 日交易抓取與 `aggregate_sbl_daily`
- `src/sbl_calc/data/market_fetcher.py` — Yahoo Finance OHLCV 與 FinMind 融資餘額抓取
- `src/sbl_calc/features/builder.py` — 純函式 `build_symbol_features` (`<= t` 零洩漏) 與 `attach_horizon_targets`
- `src/sbl_calc/modeling/` — scikit-learn 模型、校準、匯出（Phase 2–3 輸出）
- `src/sbl_calc/pipeline.py` — `run_tracer_slice` 端到端入口
- `src/sbl_calc/splits/walk_forward.py` — Walk-Forward 時間切分

<canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `C:/Users/ricky/OneDrive/文件/投資決策平台/server.py` (`ThreadingHTTPServer`, `SimpleHTTPRequestHandler`, `_http_json`, `_http_text`, `_cached`, `UpstreamError`, `fetch_yahoo_chart`, `resolve_yahoo`, `_load_tw_stock_margin`): 本地伺服器、HTTP 請求、TTL 快取、錯誤降級、台股代號正規化、融資餘額抓取邏輯可直接復用。
- `C:/Users/ricky/OneDrive/文件/投資決策平台/site/public/`：既有前端介面 HTML/CSS/JS，可作為 Phase 5 系統端 v1 UI 的直接參考與複製基礎。
- `src/sbl_calc/features/builder.py` (`build_symbol_features`, `attach_horizon_targets`): 純函式特徵建構，可同時供 Phase 2–3 研究批次計算與 Phase 5 單一個股即時推論共用，避免 Training-Serving Skew。

### Established Patterns
- 本專案 `src/sbl_calc/` 已具備完整資料管線與模型管線（Phase 1 完整，Phase 2–3 規劃中），Phase 5 建置於此基礎上新增伺服器與前端推論介面。
- 參考平台偏好低依賴、可離線降級且具清楚來源標示的資料存取層設計（Python 標準庫 `urllib.request`，不依賴 `requests`）。

### Integration Points
- Phase 5 從 Phase 2 取得已訓練模型與前處理管線成品（序列化檔案），從 Phase 3 取得分位策略利率演算法與最佳化目標函數。
- Phase 5 將即時抓取的資料（SBL、融資、股價）透過 Phase 1 特徵純函式轉為推論特徵，載入 Phase 2–3 成品做即時推論，輸出各週期與分位策略推薦利率。
- Phase 5 不負責模型訓練，僅執行推論與展示。

<code_context>

<specifics>
## Specific Ideas

- 使用者明確要求系統端 v1 僅載入已訓練模型做即時推論，不含介面端訓練功能，避免 v1 過度膨脹。
- Phase 5 需要「一鍵啟動」腳本，使用者輸入任一台股代號後即可自動抓取資料、載入模型推論、展示結果。
- 對資料缺漏或非借券活躍標的，介面需提供明確狀態提示，不得偽填補或隱性降級導致使用者誤判。

<specifics>

<deferred>
## Deferred Ideas

- 多標的批次監控清單與推薦利率變動提醒（v2，SYST-V2-01）
- 介面內建自訂空置機會成本 `c(H)` 與風險厭惡參數調整（v2，SYST-V2-02）
- 定期自動化資料更新與離線重訓排程腳本（v2，MODL-V2-01）

<deferred>

---

*Phase: 05-live-inference*
*Context gathered: 2026-12-05*
