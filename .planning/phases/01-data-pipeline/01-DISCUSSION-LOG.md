# Phase 1: 資料管線與特徵工程 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-04
**Phase:** 01-資料管線與特徵工程
**Areas discussed:** 標的篩選與日費率聚合口徑, 未來 1/3/5/20 天目標標籤定義, 缺漏值、波動率口徑與時間對齊規則, Walk-Forward 切分與本地快取格式

---

## 灰色地帶選擇與討論範圍

| Option | Description | Selected |
|--------|-------------|----------|
| 標的篩選與日費率聚合口徑 | 上市／上櫃範圍、ETF 排除與否，以及同日多筆借券成交如何聚合（加權均價、最高／分位或保留分佈） | |
| 未來 1/3/5/20 天目標標籤定義 | 預測未來區間的最高可成交費率、加權均價或期末費率，以及期間「無成交」樣本的處理方式 | |
| 缺漏值、波動率口徑與時間對齊規則 | 無成交日／API 缺漏的填補策略，以及股價波動率與融資特徵的計算口徑 | |
| Walk-Forward 切分與本地快取格式 | 擴展窗口 vs 滑動窗口、滾動步長設定，以及資料集儲存格式（Parquet / SQLite） | |

**User's choice:** 都給你自己研究吧，自己問自己完就等我跑下一階段的GSD。重點是要能確實給使用者有用的參考利率，而不是不穩定不可靠甚至作假
**Notes:** 使用者授權代理依量化實證嚴謹度自主定案，核心底線為「產出真實、穩定、可靠且具實務參考價值的借券利率，嚴禁不穩定、不可靠或任何形式的資料造假／洩漏」。代理已檢視參考平台 `投資決策平台/server.py` 之免費報價與融資接口模式，將四大領域完整定案（D-01 至 D-10）並寫入 `01-CONTEXT.md`。

---

## the agent's Discretion

- 標的篩選與日費率聚合口徑（D-01 至 D-03）：涵蓋台股全市場（上市 TWSE 與上櫃 TPEx），保留 `market` 與 `asset_type` 標記；保留多統計量日費率分佈（`vwap_rate`、`max_rate`、`min_rate`、`median_rate`、`p75_rate`、`p90_rate`、`total_shares`、`trade_count`）；建立 Data Quality & Anti-Fake 強制稽核閘門。
- 未來 1/3/5/20 天目標標籤定義（D-04 至 D-05）：建立條件費率標籤（`target_max_rate_H`、`target_vwap_rate_H`）與成交事件標籤（`target_has_fill_H`、`target_total_shares_H`）；無成交樣本嚴禁以 0% 或前值偽填補，費率目標維持 `NaN`。
- 缺漏值、波動率口徑與時間對齊規則（D-06 至 D-08）：復用 `投資決策平台/server.py` 之 Yahoo Finance Chart API 與 FinMind 融資接口模式並落盤快取；強制 $\le t$ 零前視洩漏契約；歷史回看特徵採無偽填補設計（區分最近有效費率、`days_since_last_trade` 與活躍度）。
- Walk-Forward 切分與本地快取格式（D-09 至 D-10）：Expanding Window 為主並保留 Rolling 可配置參數，折間強制 `embargo_days >= 20`；原始資料增量快取，清理後主表與特徵集採 Parquet 格式。
- 證交所／櫃買中心具體借券明細 API 端點、節流重試策略、Python 目錄結構與流動性分層門檻留待 Phase 1 研究與規劃階段依實測結果定案。

## Deferred Ideas

None — discussion stayed within phase scope
