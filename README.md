<div align="center">

# 股票出借利息計算機

### Taiwan SBL Lending-Rate Calculator

```
2330  TWSE   2,260.00  −55.00  −2.38%     r* 2.21%   ·   P(FILL) 42.6%   ·   E[R_ann] 0.88%/yr
```

**出借股票之前，先知道該掛多少。**

台股雙向借券市場沒有公開的「出借利率建議」。掛低了是白送利息，掛高了成交不了。
這個工具把 3 年、2.7 萬筆借券成交紀錄訓練成 20 個因果預測模型，在你輸入代號後一秒內
給出 1 / 3 / 5 / 20 天四個天期的建議掛單利率，以及保守 / 平衡 / 積極三種風險偏好下的
預期成交率與年化期望報酬。

Everything runs locally. No API keys, no model training, no data leaves your machine.

![alpha](https://img.shields.io/badge/status-alpha-f0a100?style=flat-square)
![python](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-GPL--3.0-cc0000?style=flat-square)
![models](https://img.shields.io/badge/models-scikit--learn-349beb?style=flat-square)
![tests](https://img.shields.io/badge/tests-83%20passing-3fb950?style=flat-square)

</div>

---

## 為什麼需要它

| 你的處境 | 工具的答案 |
| --- | --- |
| 「掛 1% 會不會太低？」 | 該標的在 1 天期下的預測成交價帶與建議 `r*` |
| 「掛高一點多賺多少、成交率掉多少？」 | 三條策略的「利率 — 成交率 — 年化報酬」權衡曲線 |
| 「等幾天比較有機會成交？」 | 1 / 3 / 5 / 20 天四期，各有獨立的 `r*` 與 `P(fill)` |
| 「最近借券利率是不是已經被打下來了？」 | 一年借券 VWAP / MAX / 成交量能走勢 |

`r*` 不是猜的。它是預期年化報酬函數的極大值：

$$\max_{r}\ E[R_{\text{ann}}(r,H)] = P(\text{fill}\mid r,H)\cdot r - \big(1-P(\text{fill}\mid r,H)\big)\cdot c_{\text{opp}}\cdot\frac{H}{20}$$

成交機率越高不代表收益越好——掛太高時機會成本會吃掉全部利息收入。
這條曲線的形狀決定了每個天期、每檔股票的最佳掛單點。

---

## 30 秒開始

```powershell
git clone https://github.com/ricky5932TW/Taiwan-Stock-Market-Short-Selling-Interest-Rate-Calculator.git
cd Taiwan-Stock-Market-Short-Selling-Interest-Rate-Calculator
uv sync          # 依 pyproject.toml + uv.lock 裝好全部依賴
start.bat        # 雙擊也行：啟動服務、自動開瀏覽器
```

開啟 <http://127.0.0.1:4174/>。輸入 `2330` 按 GO。

命令列版本：

```powershell
uv run python server.py --port 4174
```

**系統需求** — Python 3.12+、[`uv`](https://docs.astral.sh/uv/)、約 800 MB 磁碟
（虛擬環境約 400 MB；已訓練模型與資料快照已隨 repo 附上，clone 下來即可推論，不需要重訓）。

---

## 畫面

一台 Bloomberg 風格的工作檯。上半場是標的的歷史走勢與借券利率，下半場是成交率與收益的權衡曲線。

![股票出借利息計算機 — 2330 一年同步走勢與撮合區視圖](docs/screenshot.jpg)

- **KPI 帶**：`r*`、預期成交機率、年化期望報酬、重疊撮合區間、最新收盤與 20D 波動率、近期借券 VWAP 與活躍度
- **PANE 1**：一年日 K × 20D 波動率 × 歷史借券 VWAP / MAX / 成交量能，三軸同步，可拖曳平移與縮放
- **PANE 2**：借出方目標價 vs 借入方願付價的利率帶重疊視圖，直接看出「多少利率兩邊都肯成交」
- **PANE 3**：`P(FILL | r)` 與 `E[R_ann(r)]` 的供需撮合曲線，`r*` 標記在期望報酬的峰頂

---

## 怎麼用

1. **輸入代號** — 頂欄輸入台股代號（4–6 碼，如 `2330`、`00878`），按 GO。右上角會顯示 `MODEL READY`。
2. **切天期** — `1D` / `3D` / `5D` / `20D` 代表你願意掛著等的天數。天期越長，基礎成交率越高、時間成本也越高。
3. **讀三張策略卡**：
   - **保守**（成交率 10 分位）— 提高成交優先，掛最低利率
   - **平衡**（中位數）— 期望報酬極大值，即 `r*`
   - **積極**（成交率 90 分位）— 追利息優先，掛最高利率
4. **調折扣** — `折扣` 下拉選單用 50%–100% 的比例壓低推薦利率，抵銷 TWSE 借券成交資料中
   `max_rate` 一欄的樂觀偏差（成交極值被當成可重複掛單的水準）。想穩健一點就選 90%。

畫面每個數字都能點擊或 hover 看完整數值；資料來源會標在狀態橫條上
（`TWSE_live+local_cache`、`Yahoo Finance`、`FinMind`）。

---

## 它怎麼算的

```
2330 ──► 因果特徵（只使用 ≤ t 的資料，無未來函數）
          │  20D 已實現波動率、借券 VWAP q90、近期 max_rate、margin 餘額…
          ▼
       7-fold Walk-Forward 分位迴歸（20 個 L×H 格子：L∈{5,20,60,120,240}，H∈{1,3,5,20}）
          ▼
       P(fill | r, H)  ← Phase 3 風險函數模型 + Isotonic 單調投影
          ▼
       E[R_ann(r,H)] = P(fill)·r − (1 − P(fill))·c_opp·(H/20)
          ▼
       r* = argmax E[R_ann]    +    三分位策略（q = 0.1 / 0.5 / 0.9）
```

**沒有洩漏。** 每個特徵的計算式都以觀測日 `t` 為上界（`build_symbol_features` 有洩漏稽核報告佐證）。
**沒有萬用模型。** 每個 (回看天期 × 預測天期) 格子各自訓練、各自挑選最佳回看長度，
掛載的是該格子表現最好的那個。

**實證結果（7-fold 樣本外回測，Phase 3）**

| 策略 | 成交率 | 實現年化報酬 |
| --- | --- | --- |
| 博弈最佳化（本工具） | 37.0% | **1.375** |
| 天真的池平均掛單 | 64.4% | 1.243 |

以低兩成五的成交率換取更高的實現報酬——這就是 `r*` 在做的事。

**誠實的限制**：模型在短天期（1 天）上的改善率接近於零，甚至略負；
優勢集中在 5 / 20 天等中長天期。模型本身只學到中等的解釋力
（最佳格子 OOF MAE ≈ 1.56 分位損失），**不要把它當成聖杯**。

---

## HTTP API

推論邏輯與前端完全解耦，服務跑起來後可以直接呼叫。

| 端點 | 說明 |
| --- | --- |
| `GET /api/health` | 服務、靜態資源與已載入模型的健康狀態 |
| `GET /api/quote?symbol=2330` | 即時報價（Yahoo Finance v8 chart，含 60 秒 TTL 快取） |
| `GET /api/infer?symbol=2330` | SBL 出借利率推論：四天期 × 三分位策略 |

可選參數：`live=0` 關閉即時抓取（只用本地快取）、`haircut=0.9` 設定保守利率折扣（0.50–1.00）。

```bash
curl "http://127.0.0.1:4174/api/infer?symbol=2330&haircut=0.9"
```

```json
{
  "symbol": "2330",
  "available": true,
  "source": { "sbl": "TWSE_live+local_cache", "price": "Yahoo Finance", "margin": "FinMind", "model": "sbl-v1 (train_end=2025-06-19)" },
  "horizons": {
    "1": {
      "horizon_days": 1,
      "predicted_rate_pct": 0.8634,
      "model_lookback_days": 20,
      "optimal_rate_pct": 2.208,
      "optimal_fill_rate": 0.4256,
      "expected_return_max": 0.8822,
      "strategies": {
        "conservative": { "label": "保守", "quantile": 0.1, "recommended_rate_pct": 1.3094, "expected_fill_rate": 0.5934, "expected_return": 0.7363 },
        "balanced":     { "label": "平衡", "quantile": 0.5, "recommended_rate_pct": 2.2089, "expected_fill_rate": 0.4254, "expected_return": 0.8822 },
        "aggressive":   { "label": "積極", "quantile": 0.9, "recommended_rate_pct": 3.3583, "expected_fill_rate": 0.2373, "expected_return": 0.7206 }
      }
    }
  }
}
```

`/api/infer` 會標回資料來源。上游掛掉時不是靜默失敗，而是降級
（例如 TWSE 抓不到就退回本地快取，並在 `warnings` 說明）。

---

## 專案結構

```
├── server.py                  # 本地 HTTP 服務 + /api/* 推論 API（標準庫，無框架）
├── start.bat                  # Windows 一鍵啟動
├── site/public/               # Bloomberg Terminal 風格前端（零 CDN、零外部依賴）
│   ├── index.html             #   300 行語意化結構
│   ├── app.js                 #   1,900 行圖表渲染，全部走 textContent，無 XSS 面
│   └── style.css              #   終端主題（亮/暗、等寬字、克里夫蘭調色盤）
├── models/                    # 已訓練模型（Phase 2 bundle 描述 + Phase 3 風險函數）
├── data/processed/            # 推論所需的資料快照與資料品質報告
├── src/
│   ├── sbl_calc/              # 資料擷取、特徵建構、品質把關、推論引擎
│   ├── game/                  # 風險函數、期望報酬、最佳化、分位策略、回測
│   └── eval/                  # 校準、PIT、特徵歸因、跨天期與走勢圖表
├── tests/                     # 83 個測試（4 個研究交接包測試，無 research/ 時自動跳過）
├── train_hazard_rate.py       # Phase 3 風險函數模型訓練
└── train_optimal_rates.py     # 各天期最佳利率求解與匯出
```

**資料全部來自公開來源**：證交所借券成交（`t13sa710`）、Yahoo Finance 日 K、
FinMind 融資融券餘額。根目錄的 `t13sa710.csv` 是訓練用的全市場借券成交彙總（約 80 MB），
一併放在 repo 裡，這樣訓練 pipeline 才能直接讀取；其餘原始資料快取（`data/raw/`）
與大型訓練中間產物不入庫，可用 pipeline 重新產生。

---

## 測試

```powershell
uv run pytest          # 83 passed, 1 skipped
```

涵蓋因果特徵、走勢切割、校準（PIT / pinball loss）、單調投影、最佳化收斂性、
分位策略邊界條件、回測、推論端到端、目錄穿越防護，以及研究交接包的數字一致性。
其中 4 個交接包測試只在 `research/` 存在時執行（該目錄不對外公開），會自動跳過；
1 個即時 smoke test 需 `RUN_LIVE_SMOKE=1`（會真的打 TWSE / Yahoo / FinMind）。

---

## Alpha 版狀態

這是 **alpha 版**。功能完整但還在演進：

- 訓練資料截至 2025-06-19；市況改變後建議重跑訓練 pipeline
- 5 / 20 天等中長天期的訊號較明顯；冷門標的或極低借券量的標的推論訊號較弱
- TWSE 借券資料為每日彙總成交，**不含委託簿（order book）微觀結構**
- 目前只服務上市（TWSE）股票；TPEx 上櫃資料來源已停用
- 前端為單頁、無多語系切換；無使用者帳號或歷史紀錄

已知改善方向見 [Roadmap](#roadmap)。

---

## 免責聲明

**這不是投資建議。** 輸出的所有利率、成交率與期望報酬都是統計推論結果，
不是保證、也不是操作建議。實際借券成交還取決於你的券商、對手方、庫存、成交流程與法規。

軟體依 GPL-3.0 以「現狀」提供，**不附任何保證**。使用本軟體造成的任何損失由使用者自行承擔。

台股借券有其制度細節（借券費率計算方式、還券期限、擔保品），下單前請確認你的券商規則。

---

## Roadmap

- [x] 5 回看 × 4 天期 20 格模型訓練、7-fold Walk-Forward 校準
- [x] 即時單股推論（本地快取 + TWSE / Yahoo / FinMind live backfill）
- [x] Bloomberg Terminal 風格工作檯、三策略卡片、撮合曲線
- [ ] TPEx 上櫃資料來源（替代端點調研中）
- [ ] 批次推論 / 觀察清單
- [ ] 推薦利率相對於當日實際成交 VWAP 的歷史命中率追蹤
- [ ] 模型重訓的一鍵腳本（不用手動跑訓練 pipeline）

---

## 授權

**[GPL-3.0-or-later](LICENSE.txt)** — 強 copyleft（著佐權）。

你可以自由使用、研究、修改、散布本專案，但**任何衍生作品必須以相同授權開源**，
併同附上原始版權宣告、授權條款、免責宣告與本授權條文副本。
散布物件碼時必須提供對應的原始碼（或以書面要約方式提供）。詳細條件見 [LICENSE.txt](LICENSE.txt) 第 4–6 節。

本專案使用之模型與資料不另行列舉第三方著作權宣告；上游 API 的使用條款由各服務提供者訂定。