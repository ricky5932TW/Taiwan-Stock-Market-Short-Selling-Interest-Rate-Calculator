"use strict";

/* 股票出借利息計算機 — 前端推論互動邏輯 (Phase 5, SYST-01 / SYST-02)
 * 僅呼叫 /api/health、/api/quote、/api/infer；無任何模型訓練功能 (D-02)。
 * 所有後端欄位皆經由 textContent 安全渲染，防止 XSS (T-05-08)。
 */

(function () {
  const HORIZON_ORDER = ["1", "3", "5", "20"];

  const els = {
    form: document.getElementById("symbolForm"),
    input: document.getElementById("symbolInput"),
    submitBtn: document.getElementById("symbolSubmitBtn"),
    quickBtns: Array.from(document.querySelectorAll("[data-quick-symbol]")),
    activeQuoteBar: document.getElementById("activeQuoteBar"),
    navHealthLed: document.getElementById("navHealthLed"),
    navHealthText: document.getElementById("navHealthText"),
    statusBanner: document.getElementById("statusBanner"),
    statusBadge: document.getElementById("statusBadge"),
    statusTitle: document.getElementById("statusTitle"),
    statusMessage: document.getElementById("statusMessage"),
    statusSource: document.getElementById("statusSource"),
    summaryPane: document.getElementById("summaryPane"),
    summarySymbol: document.getElementById("summarySymbol"),
    summaryTimestamp: document.getElementById("summaryTimestamp"),
    kpiClose: document.getElementById("kpiClose"),
    kpiLastVwap: document.getElementById("kpiLastVwap"),
    kpiLastMax: document.getElementById("kpiLastMax"),
    kpiActiveRatio: document.getElementById("kpiActiveRatio"),
    kpiDaysSince: document.getElementById("kpiDaysSince"),
    kpiMargin: document.getElementById("kpiMargin"),
    strategiesPane: document.getElementById("strategiesPane"),
    strategyHorizonTag: document.getElementById("strategyHorizonTag"),
    strategyHorizonTabs: Array.from(
      document.querySelectorAll("#strategyHorizonTabs [data-horizon]")
    ),
    cardRateConservative: document.getElementById("cardRateConservative"),
    cardFillConservative: document.getElementById("cardFillConservative"),
    cardErConservative: document.getElementById("cardErConservative"),
    cardRateBalanced: document.getElementById("cardRateBalanced"),
    cardFillBalanced: document.getElementById("cardFillBalanced"),
    cardErBalanced: document.getElementById("cardErBalanced"),
    cardRateAggressive: document.getElementById("cardRateAggressive"),
    cardFillAggressive: document.getElementById("cardFillAggressive"),
    cardErAggressive: document.getElementById("cardErAggressive"),
    horizonsPane: document.getElementById("horizonsPane"),
    modelVersionTag: document.getElementById("modelVersionTag"),
    horizonsTableBody: document.getElementById("horizonsTableBody"),
    inferenceAtTag: document.getElementById("inferenceAtTag"),
    sourceAttribution: document.getElementById("sourceAttribution"),
  };

  let currentInference = null;
  let activeHorizon = "5";
  let busy = false;

  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function fmtRate(v) {
    return isFiniteNum(v) ? v.toFixed(2) + "%" : "--";
  }

  function fmtProb(v) {
    return isFiniteNum(v) ? (v * 100).toFixed(1) + "%" : "--";
  }

  function fmtNum(v, digits) {
    if (!isFiniteNum(v)) return "--";
    return v.toLocaleString("zh-TW", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function formatSources(sourceObj) {
    if (!sourceObj || typeof sourceObj !== "object") return "";
    const labels = {
      sbl: "借券",
      price: "股價",
      margin: "個股融資",
      market_margin: "大盤融資",
      model: "模型",
    };
    const parts = [];
    Object.keys(labels).forEach(function (k) {
      if (sourceObj[k]) {
        parts.push(labels[k] + ": " + String(sourceObj[k]));
      }
    });
    return parts.join(" | ");
  }

  function setStatus(level, badge, title, message, sourceText) {
    els.statusBanner.hidden = false;
    els.statusBanner.className = "status-banner status-" + level;
    els.statusBadge.textContent = badge;
    els.statusTitle.textContent = title;
    els.statusMessage.textContent = message;
    if (sourceText) {
      els.statusSource.hidden = false;
      els.statusSource.textContent = "資料來源：" + sourceText;
    } else {
      els.statusSource.hidden = true;
      els.statusSource.textContent = "";
    }
  }

  function hideResults() {
    els.summaryPane.hidden = true;
    els.strategiesPane.hidden = true;
    els.horizonsPane.hidden = true;
  }

  function renderQuoteBar(quote) {
    els.activeQuoteBar.textContent = "";
    if (!quote || !quote.available) {
      els.activeQuoteBar.textContent = quote && quote.reason
        ? quote.reason
        : "即時報價暫時無法取得";
      return;
    }
    const symSpan = document.createElement("span");
    symSpan.textContent = (quote.symbol || "") + " " + (quote.name || "") + " ";
    els.activeQuoteBar.appendChild(symSpan);

    const spotBold = document.createElement("strong");
    spotBold.textContent = isFiniteNum(quote.spot) ? quote.spot.toFixed(2) : "--";
    els.activeQuoteBar.appendChild(spotBold);

    if (isFiniteNum(quote.chg) && isFiniteNum(quote.chgPct)) {
      const chgSpan = document.createElement("span");
      const sign = quote.chg > 0 ? "+" : "";
      chgSpan.className = quote.chg > 0 ? " up" : quote.chg < 0 ? " down" : "";
      chgSpan.textContent =
        " " + sign + quote.chg.toFixed(2) + " (" + sign + quote.chgPct.toFixed(2) + "%)";
      els.activeQuoteBar.appendChild(chgSpan);
    }
  }

  function renderStrategyCards(horizonKey) {
    if (!currentInference || !currentInference.horizons) return;
    const hData = currentInference.horizons[horizonKey];
    if (!hData || !hData.strategies) return;

    activeHorizon = horizonKey;
    els.strategyHorizonTag.textContent = "基準週期：" + horizonKey + " 天";
    els.strategyHorizonTabs.forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-horizon") === horizonKey);
    });

    const cons = hData.strategies.conservative || {};
    const bal = hData.strategies.balanced || {};
    const agg = hData.strategies.aggressive || {};

    els.cardRateConservative.textContent = fmtRate(cons.recommended_rate_pct);
    els.cardFillConservative.textContent = fmtProb(cons.expected_fill_rate);
    els.cardErConservative.textContent = fmtNum(cons.expected_return, 3);

    els.cardRateBalanced.textContent = fmtRate(bal.recommended_rate_pct);
    els.cardFillBalanced.textContent = fmtProb(bal.expected_fill_rate);
    els.cardErBalanced.textContent = fmtNum(bal.expected_return, 3);

    els.cardRateAggressive.textContent = fmtRate(agg.recommended_rate_pct);
    els.cardFillAggressive.textContent = fmtProb(agg.expected_fill_rate);
    els.cardErAggressive.textContent = fmtNum(agg.expected_return, 3);
  }

  function makeStrategyCell(strat) {
    const td = document.createElement("td");
    if (!strat) {
      td.textContent = "--";
      return td;
    }
    const rateNode = document.createTextNode(fmtRate(strat.recommended_rate_pct));
    const fillSpan = document.createElement("span");
    fillSpan.className = "sub-fill";
    fillSpan.textContent = "(" + fmtProb(strat.expected_fill_rate) + ")";
    td.appendChild(rateNode);
    td.appendChild(fillSpan);
    return td;
  }

  function renderHorizonsTable(horizons) {
    els.horizonsTableBody.textContent = "";
    HORIZON_ORDER.forEach(function (hKey) {
      const hData = horizons[hKey];
      if (!hData) return;
      const tr = document.createElement("tr");

      const tdH = document.createElement("td");
      tdH.className = "col-horizon";
      tdH.textContent = hKey + " 天";
      tr.appendChild(tdH);

      const tdPred = document.createElement("td");
      tdPred.textContent = fmtRate(hData.predicted_rate_pct);
      tr.appendChild(tdPred);

      const tdOpt = document.createElement("td");
      tdOpt.className = "col-opt";
      tdOpt.textContent = fmtRate(hData.optimal_rate_pct);
      tr.appendChild(tdOpt);

      const strats = hData.strategies || {};
      tr.appendChild(makeStrategyCell(strats.conservative));
      tr.appendChild(makeStrategyCell(strats.balanced));
      tr.appendChild(makeStrategyCell(strats.aggressive));

      els.horizonsTableBody.appendChild(tr);
    });
  }

  function renderSourcePanel(data) {
    els.inferenceAtTag.textContent = "推論時間：" + (data.inference_at || "--");
    els.sourceAttribution.textContent = "";
    const p1 = document.createElement("p");
    const srcText = formatSources(data.source);
    p1.textContent = srcText
      ? "本次推論資料來源 — " + srcText
      : "資料來源：TWSE / Yahoo Finance / FinMind";
    els.sourceAttribution.appendChild(p1);

    const p2 = document.createElement("p");
    p2.textContent =
      "推論特徵嚴格採用 <= t 歷史資料（零未來洩漏）；系統端 v1 僅載入已訓練模型進行即時推論。";
    els.sourceAttribution.appendChild(p2);
  }

  function renderInference(data) {
    currentInference = data;
    const srcText = formatSources(data.source);
    renderSourcePanel(data);

    if (!data.available) {
      hideResults();
      const isErr = data.status === "error";
      setStatus(
        isErr ? "error" : "warning",
        isErr ? "ERROR" : "UNAVAILABLE",
        isErr ? "推論失敗" : "無可用推論資料",
        data.reason || "此標的無借券成交資料或資料缺漏，不顯示虛假利率。",
        srcText
      );
      return;
    }

    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    if (data.status === "partial" || warnings.length > 0) {
      const parts = [];
      if (data.reason) parts.push(data.reason);
      warnings.forEach(function (w) {
        parts.push(String(w));
      });
      setStatus(
        "warning",
        "PARTIAL",
        "部分資料可用（" + data.symbol + "）",
        parts.join("；"),
        srcText
      );
    } else {
      setStatus(
        "success",
        "OK",
        data.symbol + " 即時推論完成",
        "資料基準日：" + (data.as_of_date || "--") + "，已完成 1 / 3 / 5 / 20 天各週期與分位策略最佳化。",
        srcText
      );
    }

    const summary = data.market_summary || {};
    els.summaryPane.hidden = false;
    els.summarySymbol.textContent = data.symbol || "--";
    els.summaryTimestamp.textContent = "資料日：" + (data.as_of_date || "--");
    els.kpiClose.textContent = fmtNum(summary.latest_close, 2);
    els.kpiLastVwap.textContent = fmtRate(summary.last_valid_vwap_rate);
    els.kpiLastMax.textContent = fmtRate(summary.last_valid_max_rate);
    els.kpiActiveRatio.textContent = fmtProb(summary.sbl_active_ratio_20d);
    els.kpiDaysSince.textContent = isFiniteNum(summary.days_since_last_trade)
      ? String(Math.round(summary.days_since_last_trade)) + " 日"
      : "--";
    els.kpiMargin.textContent = fmtNum(summary.margin_balance, 0);

    els.strategiesPane.hidden = false;
    renderStrategyCards(activeHorizon);

    els.horizonsPane.hidden = false;
    els.modelVersionTag.textContent = "模型：" + (data.model_version || "--");
    renderHorizonsTable(data.horizons || {});
  }

  async function querySymbol(rawSymbol) {
    const sym = String(rawSymbol || "").trim();
    if (!sym || busy) return;
    busy = true;
    els.submitBtn.disabled = true;
    els.submitBtn.textContent = "推論中…";
    setStatus("warning", "LOADING", "正在抓取資料並推論 " + sym, "正在向後端請求借券、股價與融資資料…", "");

    const encoded = encodeURIComponent(sym);
    try {
      const [quoteRes, inferRes] = await Promise.all([
        fetch("/api/quote?symbol=" + encoded).catch(function () {
          return null;
        }),
        fetch("/api/infer?symbol=" + encoded),
      ]);

      if (quoteRes && quoteRes.ok) {
        const qData = await quoteRes.json();
        renderQuoteBar(qData);
      } else {
        renderQuoteBar({ available: false, reason: "即時報價暫時無法取得" });
      }

      const inferData = await inferRes.json();
      renderInference(inferData);
    } catch (err) {
      hideResults();
      setStatus(
        "error",
        "ERROR",
        "無法連線至本地推論伺服器",
        "請確認本地伺服器是否正在執行：" + String(err),
        ""
      );
    } finally {
      busy = false;
      els.submitBtn.disabled = false;
      els.submitBtn.textContent = "查詢";
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      if (data.model_ready) {
        els.navHealthLed.className = "nav-health-led is-ready";
        els.navHealthText.textContent = "模型就緒 · " + (data.model_version || "v1");
      } else {
        els.navHealthLed.className = "nav-health-led is-error";
        els.navHealthText.textContent = "模型未就緒";
        setStatus(
          "error",
          "MODEL ERROR",
          "已訓練模型載入失敗",
          data.model_error || "找不到 Phase 2–3 模型成品，無法執行即時推論。",
          "local model"
        );
      }
    } catch (err) {
      els.navHealthLed.className = "nav-health-led is-error";
      els.navHealthText.textContent = "伺服器離線";
    }
  }

  els.form.addEventListener("submit", function (e) {
    e.preventDefault();
    querySymbol(els.input.value);
  });

  els.quickBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const sym = btn.getAttribute("data-quick-symbol") || "";
      els.input.value = sym;
      querySymbol(sym);
    });
  });

  els.strategyHorizonTabs.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const h = btn.getAttribute("data-horizon");
      if (h) renderStrategyCards(h);
    });
  });

  checkHealth();
})();
