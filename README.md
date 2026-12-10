<div align="center">

<img src="docs/assets/hero.svg" width="100%" alt="SBL // 股票出借利息計算機 — 台股雙向借券最佳掛單利率與成交機率本地推論系統" />

<br />

<img src="docs/assets/widgets/ticker-tape.svg" width="100%" alt="台股雙向借券即時報價試算跑馬燈" />

<p>
  <img src="https://img.shields.io/badge/status-alpha-f0a100?style=flat-square" alt="status: alpha" />
  <img src="https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/license-GPL--3.0-cc0000?style=flat-square" alt="License: GPL-3.0" />
  <img src="https://img.shields.io/badge/tests-83%20passing-3fb950?style=flat-square" alt="Tests: 83 passing" />
  <img src="https://img.shields.io/badge/local--first-zero%20API%20keys-00c8ff?style=flat-square" alt="Local-First" />
</p>

<p>
  <strong>輸入台股代號，在本地端即時算出最佳出借利率。</strong><br />
  <sub>Everything runs locally. No API keys, no model training, no data leaves your machine.</sub>
</p>

<p>
  <a href="#即時展示">即時展示</a> &nbsp;·&nbsp;
  <a href="#策略與核心功能">策略與核心功能</a> &nbsp;·&nbsp;
  <a href="#運作架構">運作架構</a> &nbsp;·&nbsp;
  <a href="#快速開始">快速開始</a> &nbsp;·&nbsp;
  <a href="#操作流程">操作流程</a>
</p>

</div>

> **空頭借你的股票去放空，利率比你的房貸還便宜。**
>
> 做多的人套牢了自己扛，殺進殺出的人每天盯盤扛風險；結果另一邊，空頭用低到 `0.01%` 的利率，幾乎沒什麼成本就能借走大家手上的股票去砸盤。你辛苦存的退休金、每個月定期定額買的存股，都在不知不覺中被便宜借走、反過來壓低自己的帳面。
>
> 漲跌風險都是自己在扛，股票借出去還讓對方用地板價撿便宜，怎麼算都不划算。既然有人要借券，至少別再白白便宜他們。把該掛的利率算清楚，把本來就屬於你的利息拿回來。

<p align="center">
  <img src="docs/assets/widgets/divider.svg" width="100%" alt="" />
</p>

## 即時展示

<sub>Live Demo — 單頁式終端介面實機互動錄影，整合歷史市場走勢、供需重疊區間與三組量化策略評估。</sub>

<div align="center">

<img src="docs/assets/demo.gif" width="920" alt="股票出借利息計算機實機操作演示 — 3105 與 2330 即時推論" />

<p>
  <sub>
    實機操作：<code>3105</code> K 線與撮合曲線檢視 → <code>90%</code> / <code>100%</code> 利率折扣切換 → <code>2330</code> 即時查詢 &nbsp;·&nbsp;
    <a href="docs/assets/demo.mp4"><strong>觀看 / 下載 HD 高畫質影片 (demo.mp4, 1280×760)</strong></a>
  </sub>
</p>

</div>

<details>
<summary>展開高解析靜態截圖與終端介面結構說明（UI Anatomy）</summary>

![股票出借利息計算機 — 3105 一年同步走勢與撮合區視圖](docs/screenshot.jpg)

- **指標帶**：呈現 `最佳掛單 r*`、`預期成交機率 P(FILL | r*)`、`年化期望報酬 E[R_ann]`、`重疊撮合區間`、`最新收盤 / 20D波動率` 與 `近期借券 VWAP / 活躍度`。
- **三聯圖（GP）**：同步顯示近一年（最多 252 個交易日）K 棒（支援日 K / 週 K / 月 K 切換）、20D 波動率及歷史借券利率與成交量能，支援拖曳平移、滾輪縮放與雙擊重置。
- **撮合區（OVLP）**：對照出借方利率帶（Lender Ask）與借入方利率帶（Borrower Bid）之重疊成交區間，並繪製 `P(FILL | r)` 與 `E[R_ann(r)]` 權衡曲線。
- **策略卡**：並列保守、平衡與積極三組策略之建議利率、預估成交機率及年化期望報酬。

</details>

<p align="center">
  <img src="docs/assets/widgets/divider.svg" width="100%" alt="" />
</p>

## 策略與核心功能

<p align="center">
  <img src="docs/assets/widgets/strategy-radar.svg" width="100%" alt="保守、平衡最佳 r*、積極三組策略矩陣對照" />
</p>

| 評估維度 | 系統輸出 |
| --- | --- |
| **風險與成交權衡** | 保守、平衡、積極三組策略之掛單利率、成交機率 |
| **歷史市場基準** | 近一年日線走勢、20 日波動率及歷史借券 VWAP、最高利率與成交量能 |

<p align="center">
  <img src="docs/assets/widgets/divider.svg" width="100%" alt="" />
</p>

## 運作架構

系統以量化定價取代單憑感覺或僅依市場均價掛單的做法，在「爭取更高出借利率」與「維持理想成交機率」之間直接給出可執行的最佳報價，協助出借人穩定提升持股的額外利息收益。

<p align="center">
  <img src="docs/assets/widgets/pipeline-flow.svg" width="100%" alt="台股代號 → 即時市場資料擷取 → 成交機率估計 → 最佳化定價輸出" />
</p>

1. **台股上市標的代號** → 接收使用者指定個股或快捷標的。
2. **即時市場資料擷取** → 同步抓取日線報價、20 日波動率、歷史借券成交與融資融券餘額。
3. **成交機率估計** → 計算各掛單利率於目標天期內的預估成交機率 `P(fill | r, H)`。
4. **最佳化定價輸出** → 求解年化報酬極大值 `r*`，並提供保守、平衡、積極三組策略參考。

> **即時資料來源**：整合臺灣證券交易所雙向借券成交資料、Yahoo Finance 日線行情與 FinMind 個股及大盤融資融券餘額，輸入代號後自動擷取最新公開市場數據並於本地完成推論。

<p align="center">
  <img src="docs/assets/widgets/divider.svg" width="100%" alt="" />
</p>

## 快速開始

系統需求為 **Python 3.12+** 與 [`uv`](https://docs.astral.sh/uv/)。預訓練模型已隨專案附帶，完成環境同步後即可執行推論，無須重新訓練。

```powershell
git clone https://github.com/ricky5932TW/Taiwan-Stock-Market-Short-Selling-Interest-Rate-Calculator.git
cd Taiwan-Stock-Market-Short-Selling-Interest-Rate-Calculator
uv sync          # 依據 pyproject.toml 與 uv.lock 安裝鎖定版本之相依套件
```

啟動本地推論服務（預設監聽 `http://127.0.0.1:4174/`）：

- **CLI（跨平台）**

  ```powershell
  uv run python server.py --port 4174
  ```

- **Windows 快速啟動**：雙擊或執行 [`start.bat`](start.bat)，自動啟動服務並開啟瀏覽器。

### 操作流程

1. **指定標的**：於頂欄輸入台股上市代號（如 `2330`、`00878`）或選取快捷標的後執行查詢，確認右上角狀態顯示 `MODEL READY`。
2. **判讀策略卡**：
   - **保守**：以較低掛單利率優先提升成交確定性。
   - **平衡**：對應期望年化報酬極大值之最佳掛單利率 `r*`。
   - **積極**：以較高掛單利率爭取較高單筆息收，同時承受較低成交機率。
3. **設定利率折扣**：透過頂欄「折扣」選單於 `80%–100%` 區間調整（預設為 `100% 原值`，建議選用 `90%`），對模型輸出進行保守折減，以校正證交所公開歷史最高成交利率口徑所帶來的樂觀偏誤。

### 本地資料快取（SQLite DB）

已抓取的資料會寫入本地 SQLite 快取 `data/raw/cache.db`（stdlib `sqlite3`，無額外相依），重啟服務或 TTL 過期後不再重複呼叫 TWSE / Yahoo / FinMind：

- 覆寫位置：環境變數 `SBL_CACHE_DB` 指向其他路徑，或程式內 `PipelineConfig(db_path=..., db_enabled=False)`。`.gitignore` 已涵蓋 `data/raw/*.db`、`*.db-wal`、`*.db-shm`。
- 歷史（過去日期）列入 DB 後永不重抓；僅「今天／尾端」資料依 TTL 重新驗證（每次查詢至多一次），上游回空值不會覆寫既有列。
- DB 損毀或鎖定時自動降級沿用既有 JSON／parquet 路徑，不中斷推論。刪除 `cache.db`（連同 `-wal`／`-shm`）即可由 API 重建。
