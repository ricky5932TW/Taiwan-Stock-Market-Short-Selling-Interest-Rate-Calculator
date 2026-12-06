"use strict";

/* 股票出借利息計算機 — Bloomberg Terminal SBL Pricing Workbench (Phase 5)
 * 僅呼叫 /api/health、/api/quote、/api/infer；無任何模型訓練功能 (D-02)。
 * 所有圖表皆為純 HTML5 Canvas (Retina DPR 縮放)，零外部 CDN 依賴，全部數據皆取自後端實證推論。
 * 所有 DOM 文字輸出皆透過 textContent 安全渲染，防止 XSS。
 */

(function () {
  const HORIZON_ORDER = ["1", "3", "5", "20"];

  const COLORS = {
    bgCanvas: "#000000",
    bgPanel: "#060708",
    bgHead: "#0e1014",
    border: "#23262e",
    borderStrong: "#3a3f4b",
    textPrimary: "#f5f7fa",
    textSecondary: "#c4cad4",
    textMuted: "#7b8290",
    accent: "#ff9e00",
    accentSoft: "rgba(255, 158, 0, 0.16)",
    accentBand: "rgba(255, 158, 0, 0.22)",
    cyan: "#00d4ff",
    cyanSoft: "rgba(0, 212, 255, 0.24)",
    magenta: "#e066ff",
    vwapYellow: "#ffe57f",
    green: "#10b981",
    greenSoft: "rgba(16, 185, 129, 0.26)",
    up: "#f23645",
    down: "#089981",
    volUp: "rgba(242, 54, 69, 0.45)",
    volDown: "rgba(8, 153, 129, 0.45)",
    gridLine: "rgba(255, 158, 0, 0.12)",
    crosshair: "rgba(255, 158, 0, 0.72)",
    fontMono: "'IBM Plex Mono', 'JetBrains Mono', 'Consolas', monospace",
  };

  const els = {
    form: document.getElementById("symbolForm"),
    input: document.getElementById("symbolInput"),
    submitBtn: document.getElementById("symbolSubmitBtn"),
    quickBtns: Array.from(document.querySelectorAll("[data-quick-symbol]")),
    haircutSelect: document.getElementById("haircutSelect"),
    horizonBtns: Array.from(document.querySelectorAll("#horizonTabs [data-horizon]")),
    activeQuoteBar: document.getElementById("activeQuoteBar"),
    targetBar: document.getElementById("targetBar"),
    targetSymbolDisplay: document.getElementById("targetSymbolDisplay"),
    targetQuoteDisplay: document.getElementById("targetQuoteDisplay"),
    targetStatusBadge: document.getElementById("targetStatusBadge"),
    targetStatusText: document.getElementById("targetStatusText"),
    navHealthLed: document.getElementById("navHealthLed"),
    navHealthText: document.getElementById("navHealthText"),
    statusBanner: document.getElementById("statusBanner"),
    statusBadge: document.getElementById("statusBadge"),
    statusTitle: document.getElementById("statusTitle"),
    statusMessage: document.getElementById("statusMessage"),
    statusSource: document.getElementById("statusSource"),
    // KPI Strip
    kpiHorizonBadge: document.getElementById("kpiHorizonBadge"),
    kpiRStar: document.getElementById("kpiRStar"),
    kpiHaircutDelta: document.getElementById("kpiHaircutDelta"),
    kpiFillProb: document.getElementById("kpiFillProb"),
    kpiPredRate: document.getElementById("kpiPredRate"),
    kpiExpRet: document.getElementById("kpiExpRet"),
    kpiOverlapWidth: document.getElementById("kpiOverlapWidth"),
    kpiOverlapZone: document.getElementById("kpiOverlapZone"),
    kpiAsOfDate: document.getElementById("kpiAsOfDate"),
    kpiCloseVol: document.getElementById("kpiCloseVol"),
    kpiDaysSince: document.getElementById("kpiDaysSince"),
    kpiVwapActive: document.getElementById("kpiVwapActive"),
    // Panel 1: 1Y Chart
    chartSymbolTag: document.getElementById("chartSymbolTag"),
    timeframeBtns: Array.from(document.querySelectorAll("#timeframeTabs [data-timeframe]")),
    chartZoomInBtn: document.getElementById("chartZoomInBtn"),
    chartZoomOutBtn: document.getElementById("chartZoomOutBtn"),
    chartZoomResetBtn: document.getElementById("chartZoomResetBtn"),
    historyReadout: document.getElementById("historyReadout"),
    historyCanvas: document.getElementById("historyChartCanvas"),
    historyEmpty: document.getElementById("historyChartEmpty"),
    // Panel 2: Stance & Overlap
    stanceHorizonTag: document.getElementById("stanceHorizonTag"),
    stanceEqTag: document.getElementById("stanceEqTag"),
    overlapStatusBadge: document.getElementById("overlapStatusBadge"),
    overlapBarCanvas: document.getElementById("overlapBarCanvas"),
    curveReadout: document.getElementById("curveReadout"),
    clearingCurveCanvas: document.getElementById("clearingCurveCanvas"),
    // 3-Strategy Strip
    cardRateConservative: document.getElementById("cardRateConservative"),
    cardFillConservative: document.getElementById("cardFillConservative"),
    cardErConservative: document.getElementById("cardErConservative"),
    cardRateBalanced: document.getElementById("cardRateBalanced"),
    cardFillBalanced: document.getElementById("cardFillBalanced"),
    cardErBalanced: document.getElementById("cardErBalanced"),
    cardRateAggressive: document.getElementById("cardRateAggressive"),
    cardFillAggressive: document.getElementById("cardFillAggressive"),
    cardErAggressive: document.getElementById("cardErAggressive"),
    // Drawer / Table
    modelVersionTag: document.getElementById("modelVersionTag"),
    inferenceAtTag: document.getElementById("inferenceAtTag"),
    horizonsTableBody: document.getElementById("horizonsTableBody"),
    sourceAttribution: document.getElementById("sourceAttribution"),
  };

  let currentInference = null;
  let activeHorizon = "1";
  let activeTimeframe = "D";
  let aggregatedHistory = [];
  let viewStart = 0;
  let viewCount = 0;
  let isDraggingChart = false;
  let dragStartX = 0;
  let dragStartViewStart = 0;
  let busy = false;
  let historyHoverIdx = -1;
  let curveHoverIdx = -1;

  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function fmtRate(v, digits) {
    const d = typeof digits === "number" ? digits : 2;
    return isFiniteNum(v) ? v.toFixed(d) + "%" : "--";
  }

  function fmtProb(v) {
    return isFiniteNum(v) ? (v * 100).toFixed(1) + "%" : "--";
  }

  function fmtEr(v) {
    return isFiniteNum(v) ? v.toFixed(2) + "%/年" : "--";
  }

  function fmtNum(v, digits) {
    if (!isFiniteNum(v)) return "--";
    return v.toLocaleString("zh-TW", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtLots(shares) {
    if (!isFiniteNum(shares)) return "--";
    const lots = shares / 1000;
    if (lots >= 1000) return Math.round(lots).toLocaleString("zh-TW") + "張";
    if (lots >= 10) return lots.toFixed(1) + "張";
    return lots.toFixed(2) + "張";
  }

  function getSelectedHaircut() {
    if (!els.haircutSelect) return "0.9";
    const val = parseFloat(els.haircutSelect.value);
    return Number.isFinite(val) ? String(val) : "0.9";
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
    els.statusBanner.title = [badge, title, message, sourceText].filter(Boolean).join(" | ");
    els.statusBadge.textContent = badge;
    els.statusTitle.textContent = title;
    els.statusMessage.textContent = message;
    if (sourceText) {
      els.statusSource.hidden = false;
      els.statusSource.textContent = sourceText;
    } else {
      els.statusSource.hidden = true;
      els.statusSource.textContent = "";
    }
  }

  function hideStatus() {
    els.statusBanner.hidden = true;
    els.statusBanner.title = "";
  }

  function setTargetStatus(mode, text) {
    if (els.targetBar) {
      els.targetBar.classList.toggle("is-updating", mode === "updating");
    }
    if (!els.targetStatusBadge || !els.targetStatusText) return;
    els.targetStatusBadge.className = "target-status mono is-" + mode;
    els.targetStatusText.textContent = text;
  }

  function syncInputPrompt() {
    if (!els.form || !els.input) return;
    const shouldPrompt = !currentInference && !busy && !els.input.value.trim();
    els.form.classList.toggle("is-prompting", shouldPrompt);
  }

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function drawHatchRect(ctx, x, y, w, h, strokeColor, fillColor) {
    if (w <= 0 || h <= 0) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.fillStyle = fillColor;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1;
    const step = 8;
    for (let sx = x - h; sx < x + w + h; sx += step) {
      ctx.beginPath();
      ctx.moveTo(sx, y + h);
      ctx.lineTo(sx + h, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  // =========================================================================
  // PANEL 1: 1-YEAR SYNCHRONIZED 3-PANE CHART (K-BAR + VOL/SBL RATE + SBL VOL)
  // =========================================================================
  const HISTORY_LAYOUT = {
    padLeft: 56,
    padRight: 62,
    padTop: 15,
    padBottom: 23,
    gap: 11,
  };

  function getTimeframeLabel(tf) {
    if (tf === "W") return "週K";
    if (tf === "M") return "月K";
    return "日K";
  }

  function getIsoWeekMonday(dateStr) {
    const parts = String(dateStr || "").split("-");
    if (parts.length !== 3) return dateStr;
    const y = parseInt(parts[0], 10);
    const m = parseInt(parts[1], 10);
    const d = parseInt(parts[2], 10);
    if (!Number.isFinite(y) || !Number.isFinite(m) || !Number.isFinite(d)) return dateStr;
    const dt = new Date(Date.UTC(y, m - 1, d));
    const dow = (dt.getUTCDay() + 6) % 7;
    dt.setUTCDate(dt.getUTCDate() - dow);
    const yy = dt.getUTCFullYear();
    const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(dt.getUTCDate()).padStart(2, "0");
    return yy + "-" + mm + "-" + dd;
  }

  function aggregateHistoryRows(dailyRows, tf) {
    if (!Array.isArray(dailyRows) || dailyRows.length === 0) return [];
    if (tf === "D") {
      return dailyRows.map(function (r) {
        const hasSbl = isFiniteNum(r.sbl_vwap_rate) || isFiniteNum(r.sbl_max_rate);
        return Object.assign({}, r, {
          startDate: r.date,
          label: r.date,
          sbl_trade_days: hasSbl ? 1 : 0,
        });
      });
    }

    const buckets = [];
    const bucketMap = Object.create(null);
    for (let i = 0; i < dailyRows.length; i++) {
      const r = dailyRows[i];
      if (!r || !r.date) continue;
      const key = tf === "W" ? getIsoWeekMonday(r.date) : String(r.date).slice(0, 7);
      let b = bucketMap[key];
      if (!b) {
        b = {
          key: key,
          startDate: r.date,
          date: r.date,
          open: null,
          high: -Infinity,
          low: Infinity,
          close: null,
          volume: 0,
          volatility_20d: null,
          sbl_shares: 0,
          sbl_vwap_weighted_sum: 0,
          sbl_vwap_weight_shares: 0,
          sbl_vwap_simple_sum: 0,
          sbl_vwap_count: 0,
          sbl_max_rate: -Infinity,
          has_sbl_max: false,
          sbl_trade_days: 0,
        };
        bucketMap[key] = b;
        buckets.push(b);
      }

      b.date = r.date;
      if (b.open === null && isFiniteNum(r.open)) b.open = r.open;
      if (isFiniteNum(r.high) && r.high > b.high) b.high = r.high;
      if (isFiniteNum(r.low) && r.low < b.low) b.low = r.low;
      if (isFiniteNum(r.close)) b.close = r.close;
      if (isFiniteNum(r.volume) && r.volume > 0) b.volume += r.volume;
      if (isFiniteNum(r.volatility_20d)) b.volatility_20d = r.volatility_20d;

      const dayShares = isFiniteNum(r.sbl_shares)
        ? r.sbl_shares
        : (isFiniteNum(r.sbl_volume) ? r.sbl_volume : (isFiniteNum(r.sbl_lots) ? r.sbl_lots * 1000 : 0));
      if (dayShares > 0) b.sbl_shares += dayShares;

      const hasVwap = isFiniteNum(r.sbl_vwap_rate);
      const hasMax = isFiniteNum(r.sbl_max_rate);
      if (hasVwap) {
        b.sbl_vwap_simple_sum += r.sbl_vwap_rate;
        b.sbl_vwap_count += 1;
        if (dayShares > 0) {
          b.sbl_vwap_weighted_sum += r.sbl_vwap_rate * dayShares;
          b.sbl_vwap_weight_shares += dayShares;
        }
      }
      if (hasMax) {
        if (r.sbl_max_rate > b.sbl_max_rate) b.sbl_max_rate = r.sbl_max_rate;
        b.has_sbl_max = true;
      }
      if (hasVwap || hasMax) {
        b.sbl_trade_days += 1;
      }
    }

    return buckets.map(function (b) {
      let vwap = null;
      if (b.sbl_vwap_weight_shares > 0) {
        vwap = b.sbl_vwap_weighted_sum / b.sbl_vwap_weight_shares;
      } else if (b.sbl_vwap_count > 0) {
        vwap = b.sbl_vwap_simple_sum / b.sbl_vwap_count;
      }
      return {
        date: b.date,
        startDate: b.startDate,
        label: tf === "M" ? b.key : b.date,
        open: b.open,
        high: Number.isFinite(b.high) ? b.high : null,
        low: Number.isFinite(b.low) ? b.low : null,
        close: b.close,
        volume: Math.round(b.volume),
        volatility_20d: b.volatility_20d,
        sbl_vwap_rate: vwap,
        sbl_max_rate: b.has_sbl_max ? b.sbl_max_rate : null,
        sbl_volume: Math.round(b.sbl_shares),
        sbl_shares: Math.round(b.sbl_shares),
        sbl_lots: Math.round((b.sbl_shares / 1000) * 100) / 100,
        sbl_trade_days: b.sbl_trade_days,
      };
    });
  }

  function clampViewport() {
    const n = aggregatedHistory.length;
    if (n === 0) {
      viewStart = 0;
      viewCount = 0;
      return;
    }
    const minCount = Math.min(n, activeTimeframe === "M" ? 4 : 12);
    const rawCount = viewCount > 0 ? viewCount : n;
    viewCount = Math.max(minCount, Math.min(n, Math.round(rawCount)));
    const maxStart = Math.max(0, n - viewCount);
    viewStart = Math.max(0, Math.min(maxStart, Math.round(viewStart)));
  }

  function rebuildAggregatedHistory(resetZoom) {
    const dailyRows = (currentInference && Array.isArray(currentInference.history_1y))
      ? currentInference.history_1y
      : [];
    aggregatedHistory = aggregateHistoryRows(dailyRows, activeTimeframe);

    const maPeriod = activeTimeframe === "D" ? 20 : 5;
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < aggregatedHistory.length; i++) {
      const r = aggregatedHistory[i];
      if (isFiniteNum(r.close)) {
        sum += r.close;
        cnt++;
      }
      if (i >= maPeriod && isFiniteNum(aggregatedHistory[i - maPeriod].close)) {
        sum -= aggregatedHistory[i - maPeriod].close;
        cnt--;
      }
      r.ma = (i >= maPeriod - 1 && cnt === maPeriod) ? (sum / maPeriod) : null;
    }

    if (resetZoom) {
      viewStart = 0;
      viewCount = aggregatedHistory.length;
    }
    clampViewport();
  }

  function zoomHistoryChart(factor, anchorRatio) {
    const n = aggregatedHistory.length;
    if (n === 0) return;
    clampViewport();
    const ratio = typeof anchorRatio === "number" ? Math.max(0, Math.min(1, anchorRatio)) : 0.5;
    const anchorIdx = viewStart + ratio * viewCount;
    const oldCount = viewCount;
    const minCount = Math.min(n, activeTimeframe === "M" ? 4 : 12);
    let nextCount = Math.round(oldCount * factor);
    if (nextCount === oldCount) {
      nextCount = factor < 1 ? oldCount - 1 : oldCount + 1;
    }
    viewCount = Math.max(minCount, Math.min(n, nextCount));
    viewStart = Math.round(anchorIdx - ratio * viewCount);
    clampViewport();
    historyHoverIdx = -1;
    renderHistoryChart();
  }

  function computeHistoryGeometry(w, h) {
    const plotW = Math.max(40, w - HISTORY_LAYOUT.padLeft - HISTORY_LAYOUT.padRight);
    const totalH = Math.max(120, h - HISTORY_LAYOUT.padTop - HISTORY_LAYOUT.padBottom - HISTORY_LAYOUT.gap * 2);
    const p1H = Math.floor(totalH * 0.44);
    const p2H = Math.floor(totalH * 0.38);
    const p3H = Math.max(56, totalH - p1H - p2H);
    const p1Top = HISTORY_LAYOUT.padTop;
    const p2Top = p1Top + p1H + HISTORY_LAYOUT.gap;
    const p3Top = p2Top + p2H + HISTORY_LAYOUT.gap;
    return {
      plotX: HISTORY_LAYOUT.padLeft,
      plotW: plotW,
      p1: { top: p1Top, height: p1H, bottom: p1Top + p1H },
      p2: { top: p2Top, height: p2H, bottom: p2Top + p2H },
      p3: { top: p3Top, height: p3H, bottom: p3Top + p3H },
    };
  }

  function updateHistoryReadout(rows, idx) {
    if (!rows || rows.length === 0) {
      els.historyReadout.textContent = "尚無 1 年歷史資料";
      return;
    }
    const i = idx >= 0 && idx < rows.length ? idx : rows.length - 1;
    const d = rows[i];
    const tfLbl = getTimeframeLabel(activeTimeframe);
    const dateLbl = activeTimeframe === "D"
      ? d.date
      : (d.startDate && d.startDate !== d.date ? d.startDate + "~" + d.date : d.date);
    const vwapTxt = isFiniteNum(d.sbl_vwap_rate) ? fmtRate(d.sbl_vwap_rate, 2) : "無借券成交";
    const maxTxt = isFiniteNum(d.sbl_max_rate) ? fmtRate(d.sbl_max_rate, 2) : "無借券成交";
    const parts = [
      "[" + tfLbl + "] " + dateLbl,
      "O:" + fmtNum(d.open, 2) + " H:" + fmtNum(d.high, 2) + " L:" + fmtNum(d.low, 2) + " C:" + fmtNum(d.close, 2),
      "股量:" + fmtLots(d.volume),
      "20D波動:" + (isFiniteNum(d.volatility_20d) ? d.volatility_20d.toFixed(1) + "%" : "--"),
      "借券VWAP:" + vwapTxt,
      "借券MAX:" + maxTxt,
      "借券量:" + (isFiniteNum(d.sbl_lots) && d.sbl_lots > 0 ? fmtNum(d.sbl_lots, 1) + "張" : "0張"),
    ];
    els.historyReadout.textContent = parts.join("  |  ");
  }

  function drawPaneCornerLabel(ctx, text, x, y) {
    ctx.font = "600 11px " + COLORS.fontMono;
    const padX = 5;
    const tw = ctx.measureText(text).width + padX * 2;
    ctx.fillStyle = "rgba(6, 7, 8, 0.84)";
    ctx.fillRect(x - 2, y - 11, tw, 15);
    ctx.fillStyle = COLORS.textSecondary;
    ctx.textAlign = "left";
    ctx.fillText(text, x + 2, y);
  }

  function drawRateMarkers(ctx, visRows, field, xOf, yRate, rateMax, paneTop, color, dotRadius, isDiamond) {
    // Explicit marker on every real traded bar + outlier clip indicator (no connecting lines)
    ctx.font = "600 10.5px " + COLORS.fontMono;
    let lastClipLabelX = -Infinity;
    for (let i = 0; i < visRows.length; i++) {
      const val = visRows[i][field];
      if (!isFiniteNum(val)) continue;
      const x = xOf(i);
      const clipped = val > rateMax;
      const y = clipped ? (paneTop + 8) : yRate(val);

      if (clipped) {
        ctx.save();
        ctx.fillStyle = color;
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, y - 4);
        ctx.lineTo(x + 4.5, y + 4);
        ctx.lineTo(x - 4.5, y + 4);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        if (x - lastClipLabelX >= 42) {
          ctx.textAlign = "center";
          ctx.fillText(val.toFixed(1) + "%", x, y + 15);
          lastClipLabelX = x;
        }
        ctx.restore();
        continue;
      }

      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (isDiamond) {
        ctx.moveTo(x, y - dotRadius - 0.5);
        ctx.lineTo(x + dotRadius + 0.5, y);
        ctx.lineTo(x, y + dotRadius + 0.5);
        ctx.lineTo(x - dotRadius - 0.5, y);
        ctx.closePath();
      } else {
        ctx.arc(x, y, dotRadius, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  function renderHistoryChart() {
    const canvas = els.historyCanvas;
    if (!canvas) return;

    if (aggregatedHistory.length === 0) {
      els.historyEmpty.hidden = false;
      els.historyEmpty.style.display = "flex";
      updateHistoryReadout([], -1);
      const { ctx, w, h } = setupCanvas(canvas);
      ctx.fillStyle = COLORS.bgCanvas;
      ctx.fillRect(0, 0, w, h);
      return;
    }
    els.historyEmpty.hidden = true;
    els.historyEmpty.style.display = "none";

    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) {
      window.requestAnimationFrame(renderHistoryChart);
      return;
    }

    clampViewport();
    const visRows = aggregatedHistory.slice(viewStart, viewStart + viewCount);
    const n = visRows.length;
    if (n === 0) return;

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const g = computeHistoryGeometry(w, h);
    const stepX = g.plotW / Math.max(1, n);
    const xOf = function (i) {
      return g.plotX + (i + 0.5) * stepX;
    };

    // Active horizon recommended band
    const hData = currentInference && currentInference.horizons ? currentInference.horizons[activeHorizon] : null;
    const recCons = hData && hData.strategies && hData.strategies.conservative
      ? hData.strategies.conservative.recommended_rate_pct
      : null;
    const recAgg = hData && hData.strategies && hData.strategies.aggressive
      ? hData.strategies.aggressive.recommended_rate_pct
      : null;
    const recRStar = hData ? hData.optimal_rate_pct : null;

    // --- Compute Visible-Slice Scales ---
    let pxMin = Infinity;
    let pxMax = -Infinity;
    let volMax = 1;
    let rateMaxRaw = 1.0;
    const rateSamples = [];
    let vol20Max = 20.0;
    let vol20Min = Infinity;
    let sblLotsMax = 1.0;

    for (let i = 0; i < n; i++) {
      const r = visRows[i];
      if (isFiniteNum(r.low) && r.low < pxMin) pxMin = r.low;
      if (isFiniteNum(r.high) && r.high > pxMax) pxMax = r.high;
      if (isFiniteNum(r.ma)) {
        if (r.ma < pxMin) pxMin = r.ma;
        if (r.ma > pxMax) pxMax = r.ma;
      }
      if (isFiniteNum(r.volume) && r.volume > volMax) volMax = r.volume;
      if (isFiniteNum(r.sbl_vwap_rate)) {
        if (r.sbl_vwap_rate > rateMaxRaw) rateMaxRaw = r.sbl_vwap_rate;
        rateSamples.push(r.sbl_vwap_rate);
      }
      if (isFiniteNum(r.sbl_max_rate)) {
        if (r.sbl_max_rate > rateMaxRaw) rateMaxRaw = r.sbl_max_rate;
        rateSamples.push(r.sbl_max_rate);
      }
      if (isFiniteNum(r.volatility_20d)) {
        if (r.volatility_20d > vol20Max) vol20Max = r.volatility_20d;
        if (r.volatility_20d < vol20Min) vol20Min = r.volatility_20d;
      }
      const lots = isFiniteNum(r.sbl_lots) ? r.sbl_lots : (isFiniteNum(r.sbl_volume) ? r.sbl_volume / 1000 : 0);
      if (lots > sblLotsMax) sblLotsMax = lots;
    }

    if (isFiniteNum(recAgg) && recAgg > rateMaxRaw) rateMaxRaw = recAgg;
    if (isFiniteNum(recRStar) && recRStar > rateMaxRaw) rateMaxRaw = recRStar;

    // Outlier-resistant Pane 2 upper bound so single extreme spikes don't crush normal rates
    let rateMax = Math.max(1.0, rateMaxRaw * 1.15);
    if (rateSamples.length >= 6) {
      rateSamples.sort(function (a, b) { return a - b; });
      const p96 = rateSamples[Math.min(rateSamples.length - 1, Math.floor(rateSamples.length * 0.96))];
      const robustCap = Math.max(
        p96 * 1.35,
        isFiniteNum(recAgg) ? recAgg * 1.3 : 0,
        isFiniteNum(recRStar) ? recRStar * 1.3 : 0,
        1.0
      );
      if (rateMaxRaw > robustCap * 1.45) {
        rateMax = robustCap;
      }
    }

    if (!Number.isFinite(pxMin) || !Number.isFinite(pxMax) || pxMin >= pxMax) {
      pxMin = 0;
      pxMax = 100;
    } else {
      const pad = (pxMax - pxMin) * 0.08;
      pxMin -= pad;
      pxMax += pad;
    }

    if (!Number.isFinite(vol20Min)) vol20Min = 0;
    vol20Min = Math.max(0, Math.floor(vol20Min * 0.85));
    vol20Max = Math.max(vol20Min + 10, Math.ceil(vol20Max * 1.12));

    // Helper mappers
    const p1PriceBottom = g.p1.bottom - Math.floor(g.p1.height * 0.18);
    const yPrice = function (p) {
      return g.p1.top + ((pxMax - p) / (pxMax - pxMin)) * (p1PriceBottom - g.p1.top);
    };
    const yRate = function (rt) {
      return g.p2.bottom - (rt / rateMax) * g.p2.height;
    };
    const yVol20 = function (v20) {
      return g.p2.bottom - ((v20 - vol20Min) / (vol20Max - vol20Min)) * g.p2.height;
    };
    const ySblLots = function (lots) {
      return g.p3.bottom - (lots / (sblLotsMax * 1.12)) * g.p3.height;
    };

    // Draw pane frames & subtle grid
    const panes = [g.p1, g.p2, g.p3];
    ctx.strokeStyle = COLORS.border;
    ctx.lineWidth = 1;
    panes.forEach(function (pane) {
      ctx.strokeRect(g.plotX + 0.5, pane.top + 0.5, g.plotW, pane.height);
    });

    // Vertical date gridlines (monthly on D/W, all/adaptive on M or zoomed-in views)
    ctx.font = "11px " + COLORS.fontMono;
    let lastBucket = "";
    const dateTicks = [];
    for (let i = 0; i < n; i++) {
      const dStr = String(visRows[i].date || "");
      const tickKey = n <= 28 ? dStr : dStr.slice(0, 7);
      const tickLbl = n <= 28 ? dStr.slice(5, 10) : dStr.slice(0, 7);
      if (tickKey && tickKey !== lastBucket) {
        lastBucket = tickKey;
        dateTicks.push({ idx: i, label: tickLbl });
      }
    }
    const tickStride = Math.max(1, Math.ceil(dateTicks.length / 7));
    dateTicks.forEach(function (mt, k) {
      if (k % tickStride !== 0) return;
      const x = Math.round(xOf(mt.idx)) + 0.5;
      ctx.strokeStyle = COLORS.gridLine;
      ctx.beginPath();
      ctx.moveTo(x, g.p1.top);
      ctx.lineTo(x, g.p3.bottom);
      ctx.stroke();
      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "center";
      ctx.fillText(mt.label, x, g.p3.bottom + 15);
    });

    // =======================================================================
    // PANE 1: OHLC CANDLESTICKS + MA + STOCK VOLUME
    // =======================================================================
    ctx.font = "11px " + COLORS.fontMono;
    for (let k = 0; k <= 4; k++) {
      const frac = k / 4;
      const y = g.p1.top + frac * (p1PriceBottom - g.p1.top);
      const val = pxMax - frac * (pxMax - pxMin);
      ctx.strokeStyle = COLORS.gridLine;
      ctx.beginPath();
      ctx.moveTo(g.plotX, Math.round(y) + 0.5);
      ctx.lineTo(g.plotX + g.plotW, Math.round(y) + 0.5);
      ctx.stroke();
      ctx.fillStyle = COLORS.textSecondary;
      ctx.textAlign = "left";
      ctx.fillText(val.toFixed(val >= 100 ? 0 : 1), g.plotX + g.plotW + 6, y + 4);
    }

    const bodyW = Math.max(1.5, Math.min(18, stepX * 0.68));
    const volZoneH = g.p1.bottom - p1PriceBottom;
    for (let i = 0; i < n; i++) {
      const r = visRows[i];
      if (!isFiniteNum(r.open) || !isFiniteNum(r.high) || !isFiniteNum(r.low) || !isFiniteNum(r.close)) {
        continue;
      }
      const x = xOf(i);
      const isUp = r.close >= r.open;

      // Stock volume bar in bottom 18% of Pane 1
      if (isFiniteNum(r.volume) && r.volume > 0) {
        const vh = Math.max(1, (r.volume / volMax) * (volZoneH - 2));
        ctx.fillStyle = isUp ? COLORS.volUp : COLORS.volDown;
        ctx.fillRect(x - bodyW / 2, g.p1.bottom - vh, bodyW, vh);
      }

      // Candle wick & body
      const col = isUp ? COLORS.up : COLORS.down;
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = Math.max(1, Math.min(1.6, bodyW * 0.2));
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, yPrice(r.high));
      ctx.lineTo(Math.round(x) + 0.5, yPrice(r.low));
      ctx.stroke();

      const yO = yPrice(r.open);
      const yC = yPrice(r.close);
      const topY = Math.min(yO, yC);
      const bh = Math.max(1.5, Math.abs(yC - yO));
      ctx.fillRect(x - bodyW / 2, topY, bodyW, bh);
    }

    // MA line
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let maStarted = false;
    for (let i = 0; i < n; i++) {
      if (!isFiniteNum(visRows[i].ma)) continue;
      const x = xOf(i);
      const y = yPrice(visRows[i].ma);
      if (!maStarted) {
        ctx.moveTo(x, y);
        maStarted = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    const tfLbl = getTimeframeLabel(activeTimeframe);
    const maLbl = activeTimeframe === "D" ? "MA20" : "MA5";
    drawPaneCornerLabel(
      ctx,
      "PANE 1  " + tfLbl + " / " + maLbl + " / 成交量 (" + n + "/" + aggregatedHistory.length + ")",
      g.plotX + 6,
      g.p1.top + 15
    );

    // =======================================================================
    // PANE 2: RECOMMENDED RATE BAND + HISTORICAL SBL RATES + 20D VOLATILITY
    // =======================================================================
    ctx.font = "11px " + COLORS.fontMono;
    for (let k = 0; k <= 3; k++) {
      const frac = k / 3;
      const y = g.p2.top + frac * g.p2.height;
      const rVal = rateMax * (1 - frac);
      const vVal = vol20Max - frac * (vol20Max - vol20Min);
      ctx.strokeStyle = COLORS.gridLine;
      ctx.beginPath();
      ctx.moveTo(g.plotX, Math.round(y) + 0.5);
      ctx.lineTo(g.plotX + g.plotW, Math.round(y) + 0.5);
      ctx.stroke();

      // Left axis: SBL Rate %
      ctx.fillStyle = COLORS.cyan;
      ctx.textAlign = "right";
      ctx.fillText(rVal.toFixed(1) + "%", g.plotX - 6, y + 4);

      // Right axis: 20D Annualized Volatility %
      ctx.fillStyle = COLORS.vwapYellow;
      ctx.textAlign = "left";
      ctx.fillText(vVal.toFixed(0) + "%", g.plotX + g.plotW + 6, y + 4);
    }

    // Shaded Recommended Lending Rate Band (Conservative .. Aggressive)
    if (isFiniteNum(recCons) && isFiniteNum(recAgg)) {
      const yTop = Math.max(g.p2.top, yRate(Math.max(recCons, recAgg)));
      const yBot = Math.min(g.p2.bottom, yRate(Math.min(recCons, recAgg)));
      if (yBot > yTop) {
        ctx.fillStyle = COLORS.accentBand;
        ctx.fillRect(g.plotX, yTop, g.plotW, Math.max(2, yBot - yTop));
        ctx.strokeStyle = "rgba(255, 158, 0, 0.55)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(g.plotX, yTop);
        ctx.lineTo(g.plotX + g.plotW, yTop);
        ctx.moveTo(g.plotX, yBot);
        ctx.lineTo(g.plotX + g.plotW, yBot);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Dashed r* line + callout pill
    if (isFiniteNum(recRStar) && recRStar <= rateMax) {
      const yStar = yRate(recRStar);
      ctx.strokeStyle = COLORS.accent;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 3]);
      ctx.beginPath();
      ctx.moveTo(g.plotX, yStar);
      ctx.lineTo(g.plotX + g.plotW, yStar);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = "700 11px " + COLORS.fontMono;
      const tag = "r* " + recRStar.toFixed(2) + "%";
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = COLORS.accent;
      ctx.fillRect(g.plotX + g.plotW - tw - 2, yStar - 16, tw, 15);
      ctx.fillStyle = "#000000";
      ctx.textAlign = "left";
      ctx.fillText(tag, g.plotX + g.plotW - tw + 3, yStar - 5);
    }

    // 20D Annualized Volatility line (right axis, slightly dimmed for readability)
    ctx.strokeStyle = "rgba(255, 229, 127, 0.72)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    let volStarted = false;
    for (let i = 0; i < n; i++) {
      if (!isFiniteNum(visRows[i].volatility_20d)) continue;
      const x = xOf(i);
      const y = yVol20(visRows[i].volatility_20d);
      if (!volStarted) {
        ctx.moveTo(x, y);
        volStarted = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    // Historical SBL VWAP & MAX: scatter markers only on real traded bars
    const vwapDotR = Math.max(2.3, Math.min(4.2, stepX * 0.28));
    const maxDotR = Math.max(2.2, Math.min(3.8, stepX * 0.26));
    drawRateMarkers(ctx, visRows, "sbl_vwap_rate", xOf, yRate, rateMax, g.p2.top, COLORS.cyan, vwapDotR, false);
    drawRateMarkers(ctx, visRows, "sbl_max_rate", xOf, yRate, rateMax, g.p2.top, COLORS.magenta, maxDotR, true);

    drawPaneCornerLabel(
      ctx,
      "PANE 2  左軸:借券VWAP/MAX與推薦帶(" + activeHorizon + "D)  |  右軸:20D波動率%",
      g.plotX + 6,
      g.p2.top + 15
    );

    // =======================================================================
    // PANE 3: HISTORICAL SBL TRADED VOLUME (借券成交量能, 張)
    // =======================================================================
    ctx.font = "11px " + COLORS.fontMono;
    for (let k = 0; k <= 2; k++) {
      const frac = k / 2;
      const y = g.p3.top + frac * g.p3.height;
      const lotsVal = sblLotsMax * 1.12 * (1 - frac);
      ctx.strokeStyle = COLORS.gridLine;
      ctx.beginPath();
      ctx.moveTo(g.plotX, Math.round(y) + 0.5);
      ctx.lineTo(g.plotX + g.plotW, Math.round(y) + 0.5);
      ctx.stroke();
      ctx.fillStyle = COLORS.textSecondary;
      ctx.textAlign = "left";
      const lbl = lotsVal >= 1000 ? (lotsVal / 1000).toFixed(1) + "k張" : Math.round(lotsVal) + "張";
      ctx.fillText(lbl, g.plotX + g.plotW + 6, y + 4);
    }

    const sblBarW = Math.max(1.5, Math.min(16, stepX * 0.68));
    for (let i = 0; i < n; i++) {
      const r = visRows[i];
      const lots = isFiniteNum(r.sbl_lots) ? r.sbl_lots : (isFiniteNum(r.sbl_volume) ? r.sbl_volume / 1000 : 0);
      if (lots <= 0) continue;
      const x = xOf(i);
      const y = ySblLots(lots);
      const isSpike = lots >= sblLotsMax * 0.65;
      ctx.fillStyle = isSpike ? "rgba(255, 158, 0, 0.85)" : "rgba(0, 212, 255, 0.65)";
      ctx.fillRect(x - sblBarW / 2, y, sblBarW, Math.max(1.5, g.p3.bottom - y));
    }

    drawPaneCornerLabel(ctx, "PANE 3  歷史借券成交量能 (張)", g.plotX + 6, g.p3.top + 15);

    // =======================================================================
    // SYNCHRONIZED CROSSHAIR + FLOATING HUD TOOLTIP
    // =======================================================================
    if (!isDraggingChart && historyHoverIdx >= 0 && historyHoverIdx < n) {
      const hi = historyHoverIdx;
      const d = visRows[hi];
      const cx = Math.round(xOf(hi)) + 0.5;

      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, g.p1.top);
      ctx.lineTo(cx, g.p3.bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      // Highlight dots
      if (isFiniteNum(d.close)) {
        ctx.fillStyle = COLORS.accent;
        ctx.beginPath();
        ctx.arc(cx, yPrice(d.close), 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
      if (isFiniteNum(d.sbl_vwap_rate)) {
        ctx.fillStyle = COLORS.cyan;
        ctx.beginPath();
        ctx.arc(cx, Math.max(g.p2.top + 8, yRate(d.sbl_vwap_rate)), 4.0, 0, Math.PI * 2);
        ctx.fill();
      }
      if (isFiniteNum(d.sbl_max_rate)) {
        ctx.fillStyle = COLORS.magenta;
        ctx.beginPath();
        ctx.arc(cx, Math.max(g.p2.top + 8, yRate(d.sbl_max_rate)), 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
      if (isFiniteNum(d.volatility_20d)) {
        ctx.fillStyle = COLORS.vwapYellow;
        ctx.beginPath();
        ctx.arc(cx, yVol20(d.volatility_20d), 3.6, 0, Math.PI * 2);
        ctx.fill();
      }

      // Floating HUD tooltip
      const dateSpan = activeTimeframe === "D"
        ? d.date
        : (d.startDate && d.startDate !== d.date ? d.startDate + " ~ " + d.date : d.date);
      const vwapHud = isFiniteNum(d.sbl_vwap_rate) ? fmtRate(d.sbl_vwap_rate, 3) : "無借券成交";
      const maxHud = isFiniteNum(d.sbl_max_rate) ? fmtRate(d.sbl_max_rate, 3) : "無借券成交";
      const tradeDaysHud = activeTimeframe !== "D" && isFiniteNum(d.sbl_trade_days)
        ? " (" + d.sbl_trade_days + "日有成交)"
        : "";
      const lines = [
        "[" + tfLbl + "] " + dateSpan + "  (" + (currentInference.symbol || "") + ")",
        "收盤: " + fmtNum(d.close, 2) + "  (O:" + fmtNum(d.open, 1) + " H:" + fmtNum(d.high, 1) + " L:" + fmtNum(d.low, 1) + ")",
        "股票成交量: " + fmtLots(d.volume),
        "20D 年化波動率: " + (isFiniteNum(d.volatility_20d) ? d.volatility_20d.toFixed(2) + "%" : "--"),
        "借券均利率 (VWAP): " + vwapHud,
        "借券最高利率 (MAX): " + maxHud,
        "借券成交量: " + (isFiniteNum(d.sbl_lots) ? fmtNum(d.sbl_lots, 1) + " 張" : "0 張") + tradeDaysHud,
      ];
      ctx.font = "11.5px " + COLORS.fontMono;
      let boxW = 0;
      lines.forEach(function (ln) {
        const mw = ctx.measureText(ln).width;
        if (mw > boxW) boxW = mw;
      });
      boxW += 18;
      const lineH = 17;
      const boxH = lines.length * lineH + 10;
      let bx = cx + 13;
      if (bx + boxW > g.plotX + g.plotW - 4) {
        bx = Math.max(g.plotX + 4, cx - boxW - 13);
      }
      const by = g.p1.top + 20;

      ctx.fillStyle = "rgba(6, 7, 8, 0.94)";
      ctx.fillRect(bx, by, boxW, boxH);
      ctx.strokeStyle = COLORS.accent;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, boxW, boxH);

      lines.forEach(function (ln, li) {
        ctx.fillStyle = li === 0 ? COLORS.accent : (li >= 4 ? COLORS.cyan : COLORS.textPrimary);
        ctx.textAlign = "left";
        ctx.fillText(ln, bx + 9, by + 16 + li * lineH);
      });
    }

    updateHistoryReadout(visRows, historyHoverIdx);
  }

  // =========================================================================
  // PANEL 2A: HORIZONTAL RANGE OVERLAP BAR (LENDER ASK vs BORROWER BID)
  // =========================================================================
  function renderOverlapBar() {
    const canvas = els.overlapBarCanvas;
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const stance = currentInference && currentInference.stance_overlap
      ? currentInference.stance_overlap[activeHorizon]
      : null;

    if (!stance || !stance.lender || !stance.borrower || !stance.overlap) {
      ctx.fillStyle = COLORS.textMuted;
      ctx.font = "11px " + COLORS.fontMono;
      ctx.textAlign = "center";
      ctx.fillText("等待推論資料…", w / 2, h / 2);
      return;
    }

    const L = stance.lender;
    const B = stance.borrower;
    const O = stance.overlap;

    const padL = 122;
    const padR = 16;
    const padT = 18;
    const padB = 20;
    const plotW = Math.max(60, w - padL - padR);
    const innerH = Math.max(40, h - padT - padB);

    const maxCandidate = Math.max(
      L.aggressive || 0,
      L.unadjusted_r_star || 0,
      B.bid_high || 0,
      B.market_vwap_ref || 0,
      2.0
    );
    const axisMax = Math.ceil(maxCandidate * 1.18 * 2) / 2;
    const xOf = function (r) {
      const clamped = Math.max(0, Math.min(axisMax, r));
      return padL + (clamped / axisMax) * plotW;
    };

    // Gridlines & bottom axis
    ctx.font = "11px " + COLORS.fontMono;
    const nTicks = 5;
    for (let k = 0; k <= nTicks; k++) {
      const val = (axisMax * k) / nTicks;
      const x = Math.round(xOf(val)) + 0.5;
      ctx.strokeStyle = COLORS.gridLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, h - padB);
      ctx.stroke();

      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "center";
      ctx.fillText(val.toFixed(1) + "%", x, h - 6);
    }

    const row1Y = padT + Math.round(innerH * 0.30);
    const row2Y = padT + Math.round(innerH * 0.72);
    const barH = Math.max(12, Math.min(18, Math.round(innerH * 0.21)));
    const tickHalf = Math.round(barH / 2) + 3;

    // Overlap shaded hatched vertical zone across both tracks
    if (isFiniteNum(O.overlap_low) && isFiniteNum(O.overlap_high) && O.overlap_high >= O.overlap_low) {
      const ox1 = xOf(O.overlap_low);
      const ox2 = xOf(O.overlap_high);
      drawHatchRect(
        ctx,
        ox1,
        padT,
        Math.max(2, ox2 - ox1),
        h - padT - padB,
        "rgba(255, 158, 0, 0.35)",
        "rgba(255, 158, 0, 0.14)"
      );
      ctx.strokeStyle = COLORS.accent;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(ox1, padT);
      ctx.lineTo(ox1, h - padB);
      ctx.moveTo(ox2, padT);
      ctx.lineTo(ox2, h - padB);
      ctx.stroke();

      // Overlap header callout
      const ovLabel = "重疊撮合區 (成交帶) " + O.overlap_low.toFixed(2) + "%–" + O.overlap_high.toFixed(2) + "%";
      ctx.fillStyle = COLORS.accent;
      ctx.textAlign = "center";
      const midX = Math.max(padL + 84, Math.min(w - padR - 84, (ox1 + ox2) / 2));
      ctx.fillText(ovLabel, midX, padT - 6);
    } else {
      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "center";
      ctx.fillText("雙方區間目前無直接重疊（可調降保守折扣提高成交機率）", padL + plotW / 2, padT - 6);
    }

    // Track 1: Lender Ask (Conservative .. Aggressive, higher-rate right side)
    ctx.fillStyle = COLORS.accent;
    ctx.textAlign = "right";
    ctx.fillText("出借方目標 (偏高)", padL - 8, row1Y + 4);

    const lx1 = xOf(Math.min(L.conservative, L.aggressive));
    const lx2 = xOf(Math.max(L.conservative, L.aggressive));
    ctx.fillStyle = "rgba(255, 158, 0, 0.28)";
    ctx.fillRect(lx1, row1Y - barH / 2, Math.max(3, lx2 - lx1), barH);
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(lx1 + 0.5, row1Y - barH / 2 + 0.5, Math.max(3, lx2 - lx1), barH);

    // Unadjusted r* ghost marker if haircut applied
    if (isFiniteNum(L.unadjusted_r_star) && Math.abs(L.unadjusted_r_star - L.r_star) > 0.005) {
      const ux = xOf(L.unadjusted_r_star);
      ctx.strokeStyle = COLORS.textMuted;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(ux, row1Y - tickHalf);
      ctx.lineTo(ux, row1Y + tickHalf);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // r* diamond marker
    const rx = xOf(L.r_star);
    ctx.fillStyle = COLORS.accent;
    ctx.beginPath();
    ctx.moveTo(rx, row1Y - 7);
    ctx.lineTo(rx + 5, row1Y);
    ctx.lineTo(rx, row1Y + 7);
    ctx.lineTo(rx - 5, row1Y);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = COLORS.textPrimary;
    ctx.textAlign = "center";
    ctx.fillText("r* " + L.r_star.toFixed(2) + "%", rx, row1Y - Math.round(barH / 2) - 4);

    // Track 2: Borrower Bid WTP (lower-rate left side: market VWAP/P85 .. WTP ceiling)
    ctx.fillStyle = COLORS.cyan;
    ctx.textAlign = "right";
    ctx.fillText("借入方願付 (偏低)", padL - 8, row2Y + 4);

    const bx1 = xOf(Math.min(B.bid_low, B.bid_high));
    const bx2 = xOf(Math.max(B.bid_low, B.bid_high));
    ctx.fillStyle = "rgba(0, 212, 255, 0.22)";
    ctx.fillRect(bx1, row2Y - barH / 2, Math.max(3, bx2 - bx1), barH);
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx1 + 0.5, row2Y - barH / 2 + 0.5, Math.max(3, bx2 - bx1), barH);

    // Typical Borrower Bid marker
    const bmx = xOf(B.bid_mid);
    ctx.fillStyle = COLORS.cyan;
    ctx.beginPath();
    ctx.arc(bmx, row2Y, 4.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COLORS.cyan;
    ctx.textAlign = "center";
    ctx.fillText("願付 " + B.bid_mid.toFixed(2) + "%", bmx, row2Y + Math.round(barH / 2) + 11);

    // Market VWAP reference tick
    if (isFiniteNum(B.market_vwap_ref)) {
      const vx = xOf(B.market_vwap_ref);
      ctx.strokeStyle = COLORS.vwapYellow;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(vx, row2Y - tickHalf);
      ctx.lineTo(vx, row2Y + tickHalf);
      ctx.stroke();
    }
  }

  // =========================================================================
  // PANEL 2B: SUPPLY/DEMAND CLEARING CURVE (P(fill) vs E[R_ann])
  // =========================================================================
  const CURVE_PAD = { left: 48, right: 52, top: 20, bottom: 26 };

  function computeHistoricalRateDistribution(historyRows, rMin, rMax, binCount) {
    if (!Array.isArray(historyRows) || historyRows.length === 0) return null;
    const samples = [];
    for (let i = 0; i < historyRows.length; i++) {
      const r = historyRows[i];
      if (r && isFiniteNum(r.sbl_vwap_rate) && r.sbl_vwap_rate > 0) {
        samples.push(r.sbl_vwap_rate);
      }
    }
    if (samples.length < 2) return null;

    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i];
    const mean = sum / samples.length;

    let sqSum = 0;
    for (let i = 0; i < samples.length; i++) {
      const d = samples[i] - mean;
      sqSum += d * d;
    }
    const std = Math.sqrt(sqSum / (samples.length - 1));
    const minus1sd = Math.max(0, mean - std);
    const plus1sd = mean + std;

    const countBins = typeof binCount === "number" && binCount > 0 ? binCount : 24;
    const bins = new Array(countBins).fill(0);
    const span = Math.max(1e-6, rMax - rMin);
    const binW = span / countBins;
    for (let i = 0; i < samples.length; i++) {
      const v = samples[i];
      if (v < rMin || v > rMax) continue;
      let idx = Math.floor((v - rMin) / binW);
      if (idx >= countBins) idx = countBins - 1;
      if (idx < 0) idx = 0;
      bins[idx] += 1;
    }
    let maxBinCount = 0;
    for (let i = 0; i < bins.length; i++) {
      if (bins[i] > maxBinCount) maxBinCount = bins[i];
    }

    // Reflected Gaussian KDE across [rMin, rMax] using Silverman's robust bandwidth
    const sorted = samples.slice().sort(function (a, b) { return a - b; });
    const q25 = sorted[Math.floor((sorted.length - 1) * 0.25)];
    const q75 = sorted[Math.floor((sorted.length - 1) * 0.75)];
    const iqr = q75 - q25;
    const robustSigma = iqr > 0 && std > 0 ? Math.min(std, iqr / 1.34) : (std > 0 ? std : binW);
    const rawBw = 0.9 * robustSigma * Math.pow(samples.length, -0.2);
    const bw = Math.max(binW * 0.75, Math.min(span * 0.18, rawBw));

    const kdeSteps = 96;
    const kdeCurve = [];
    let maxKdeDensity = 0;
    for (let k = 0; k < kdeSteps; k++) {
      const r = rMin + (span * k) / (kdeSteps - 1);
      let dens = 0;
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const z1 = (r - s) / bw;
        const z2 = (r + s) / bw;
        dens += Math.exp(-0.5 * z1 * z1) + Math.exp(-0.5 * z2 * z2);
      }
      if (dens > maxKdeDensity) maxKdeDensity = dens;
      kdeCurve.push({ r: r, density: dens });
    }

    return {
      count: samples.length,
      mean: mean,
      std: std,
      minus1sd: minus1sd,
      plus1sd: plus1sd,
      bins: bins,
      maxBinCount: maxBinCount,
      binW: binW,
      kdeCurve: kdeCurve,
      maxKdeDensity: maxKdeDensity,
    };
  }

  function renderClearingCurve() {
    const canvas = els.clearingCurveCanvas;
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.fillStyle = COLORS.bgCanvas;
    ctx.fillRect(0, 0, w, h);

    const stance = currentInference && currentInference.stance_overlap
      ? currentInference.stance_overlap[activeHorizon]
      : null;
    const curve = stance && Array.isArray(stance.curve) ? stance.curve : [];

    if (curve.length < 2) {
      ctx.fillStyle = COLORS.textMuted;
      ctx.font = "11px " + COLORS.fontMono;
      ctx.textAlign = "center";
      ctx.fillText("等待供需曲線資料…", w / 2, h / 2);
      return;
    }

    const L = stance.lender;
    const O = stance.overlap;
    const plotX = CURVE_PAD.left;
    const plotY = CURVE_PAD.top;
    const plotW = Math.max(40, w - CURVE_PAD.left - CURVE_PAD.right);
    const plotH = Math.max(60, h - CURVE_PAD.top - CURVE_PAD.bottom);

    const rMin = curve[0].rate;
    const rMax = curve[curve.length - 1].rate;
    let erMin = Infinity;
    let erMax = -Infinity;
    curve.forEach(function (pt) {
      if (pt.expected_return < erMin) erMin = pt.expected_return;
      if (pt.expected_return > erMax) erMax = pt.expected_return;
    });
    erMin = Math.min(0, Math.floor(erMin * 10) / 10);
    erMax = Math.max(0.5, erMax * 1.18);

    const xOf = function (r) {
      return plotX + ((r - rMin) / Math.max(1e-6, rMax - rMin)) * plotW;
    };
    const yProb = function (p) {
      return plotY + (1 - Math.max(0, Math.min(1, p))) * plotH;
    };
    const yEr = function (er) {
      return plotY + ((erMax - er) / Math.max(1e-6, erMax - erMin)) * plotH;
    };

    // Frame & horizontal grid
    ctx.strokeStyle = COLORS.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW, plotH);

    ctx.font = "11px " + COLORS.fontMono;
    for (let k = 0; k <= 4; k++) {
      const frac = k / 4;
      const y = plotY + frac * plotH;
      const pTick = (1 - frac) * 100;
      const erTick = erMax - frac * (erMax - erMin);
      ctx.strokeStyle = COLORS.gridLine;
      ctx.beginPath();
      ctx.moveTo(plotX, Math.round(y) + 0.5);
      ctx.lineTo(plotX + plotW, Math.round(y) + 0.5);
      ctx.stroke();

      ctx.fillStyle = COLORS.cyan;
      ctx.textAlign = "right";
      ctx.fillText(pTick.toFixed(0) + "%", plotX - 6, y + 4);

      ctx.fillStyle = COLORS.accent;
      ctx.textAlign = "left";
      ctx.fillText(erTick.toFixed(1) + "%", plotX + plotW + 6, y + 4);
    }

    // X-axis rate ticks
    for (let k = 0; k <= 5; k++) {
      const rTick = rMin + ((rMax - rMin) * k) / 5;
      const x = xOf(rTick);
      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = "center";
      ctx.fillText(rTick.toFixed(1) + "%", x, plotY + plotH + 16);
    }

    // Background layer: Historical SBL transaction rate distribution + ±1σ band
    const dist = computeHistoricalRateDistribution(
      currentInference && currentInference.history_1y,
      rMin,
      rMax,
      24
    );
    if (dist) {
      const bandX1 = Math.max(plotX, xOf(dist.minus1sd));
      const bandX2 = Math.min(plotX + plotW, xOf(dist.plus1sd));
      if (bandX2 > bandX1) {
        ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
        ctx.fillRect(bandX1, plotY, bandX2 - bandX1, plotH);
      }

      if (dist.maxBinCount > 0 && dist.binW > 0) {
        for (let bi = 0; bi < dist.bins.length; bi++) {
          const cnt = dist.bins[bi];
          if (cnt <= 0) continue;
          const binR0 = rMin + bi * dist.binW;
          const binR1 = binR0 + dist.binW;
          const binMid = 0.5 * (binR0 + binR1);
          const in1Sd = binMid >= dist.minus1sd && binMid <= dist.plus1sd;
          const bx = xOf(binR0);
          const bw = Math.max(1.5, xOf(binR1) - bx - 1);
          const bh = Math.max(2, (cnt / dist.maxBinCount) * (plotH * 0.68));
          const by = plotY + plotH - bh;

          ctx.fillStyle = in1Sd ? "rgba(148, 163, 184, 0.28)" : "rgba(148, 163, 184, 0.14)";
          ctx.fillRect(bx, by, bw, bh);

          ctx.strokeStyle = in1Sd ? "rgba(203, 213, 225, 0.42)" : "rgba(148, 163, 184, 0.22)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(bx, by + 0.5);
          ctx.lineTo(bx + bw, by + 0.5);
          ctx.stroke();
        }
      }

      if (dist.kdeCurve && dist.kdeCurve.length >= 2 && dist.maxKdeDensity > 0) {
        const bottomY = plotY + plotH;
        const kdePts = dist.kdeCurve.map(function (pt) {
          return {
            x: xOf(pt.r),
            y: bottomY - (pt.density / dist.maxKdeDensity) * (plotH * 0.68),
          };
        });

        ctx.save();
        ctx.beginPath();
        ctx.rect(plotX, plotY, plotW, plotH);
        ctx.clip();

        const kdeGrad = ctx.createLinearGradient(0, plotY + plotH * 0.32, 0, bottomY);
        kdeGrad.addColorStop(0, "rgba(203, 213, 225, 0.16)");
        kdeGrad.addColorStop(1, "rgba(148, 163, 184, 0.02)");

        ctx.beginPath();
        ctx.moveTo(kdePts[0].x, bottomY);
        for (let ki = 0; ki < kdePts.length; ki++) {
          ctx.lineTo(kdePts[ki].x, kdePts[ki].y);
        }
        ctx.lineTo(kdePts[kdePts.length - 1].x, bottomY);
        ctx.closePath();
        ctx.fillStyle = kdeGrad;
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(kdePts[0].x, kdePts[0].y);
        for (let ki = 1; ki < kdePts.length; ki++) {
          ctx.lineTo(kdePts[ki].x, kdePts[ki].y);
        }
        ctx.strokeStyle = "rgba(226, 232, 240, 0.68)";
        ctx.lineWidth = 1.5;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.stroke();

        ctx.restore();
      }
    }

    // Overlap vertical band
    if (isFiniteNum(O.overlap_low) && isFiniteNum(O.overlap_high)) {
      const ox1 = Math.max(plotX, xOf(O.overlap_low));
      const ox2 = Math.min(plotX + plotW, xOf(O.overlap_high));
      if (ox2 > ox1) {
        drawHatchRect(
          ctx,
          ox1,
          plotY,
          ox2 - ox1,
          plotH,
          "rgba(255, 158, 0, 0.25)",
          "rgba(255, 158, 0, 0.11)"
        );
      }
    }

    // ±1σ and mean vertical lines
    const distMarkers = [];
    if (dist) {
      if (dist.std >= 1e-4) {
        distMarkers.push(
          { r: dist.minus1sd, lbl: "-1σ " + dist.minus1sd.toFixed(2) + "%", col: "rgba(203, 213, 225, 0.78)", dash: [4, 3] },
          { r: dist.mean, lbl: "μ " + dist.mean.toFixed(2) + "%", col: "rgba(255, 229, 127, 0.78)", dash: [2, 3] },
          { r: dist.plus1sd, lbl: "+1σ " + dist.plus1sd.toFixed(2) + "%", col: "rgba(203, 213, 225, 0.78)", dash: [4, 3] }
        );
      } else {
        distMarkers.push(
          { r: dist.mean, lbl: "μ " + dist.mean.toFixed(2) + "%", col: "rgba(255, 229, 127, 0.78)", dash: [2, 3] }
        );
      }
      distMarkers.forEach(function (dm) {
        if (!isFiniteNum(dm.r) || dm.r < rMin || dm.r > rMax) return;
        const dmx = Math.round(xOf(dm.r)) + 0.5;
        ctx.save();
        ctx.strokeStyle = dm.col;
        ctx.lineWidth = 1.2;
        ctx.setLineDash(dm.dash);
        ctx.beginPath();
        ctx.moveTo(dmx, plotY);
        ctx.lineTo(dmx, plotY + plotH);
        ctx.stroke();
        ctx.restore();
      });
    }

    // Vertical markers for conservative / r* / aggressive
    const markers = [
      { r: L.conservative, lbl: "保守", col: COLORS.green, dash: [3, 3] },
      { r: L.r_star, lbl: "r*", col: COLORS.accent, dash: [5, 2] },
      { r: L.aggressive, lbl: "積極", col: COLORS.magenta, dash: [3, 3] },
    ];
    markers.forEach(function (m) {
      if (!isFiniteNum(m.r) || m.r < rMin || m.r > rMax) return;
      const mx = Math.round(xOf(m.r)) + 0.5;
      ctx.strokeStyle = m.col;
      ctx.lineWidth = m.lbl === "r*" ? 1.5 : 1;
      ctx.setLineDash(m.dash);
      ctx.beginPath();
      ctx.moveTo(mx, plotY);
      ctx.lineTo(mx, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = m.col;
      ctx.textAlign = "center";
      ctx.fillText(m.lbl, mx, plotY - 5);
    });

    // Borrower Demand / WTP Curve: P(fill | r, H) (cyan)
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 2;
    ctx.beginPath();
    curve.forEach(function (pt, idx) {
      const x = xOf(pt.rate);
      const y = yProb(pt.p_fill);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Lender Expected Return Curve: E[R_ann(r, H)] (amber)
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    curve.forEach(function (pt, idx) {
      const x = xOf(pt.rate);
      const y = yEr(pt.expected_return);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Highlight r* points on both curves
    if (isFiniteNum(L.r_star) && isFiniteNum(O.clearing_prob_at_r_star)) {
      const hData = currentInference.horizons[activeHorizon];
      const rx = xOf(L.r_star);
      ctx.fillStyle = COLORS.cyan;
      ctx.beginPath();
      ctx.arc(rx, yProb(O.clearing_prob_at_r_star), 4, 0, Math.PI * 2);
      ctx.fill();
      if (hData && isFiniteNum(hData.expected_return_max)) {
        ctx.fillStyle = COLORS.accent;
        ctx.beginPath();
        ctx.arc(rx, yEr(hData.expected_return_max), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Rate callout pills for -1σ, μ, +1σ (drawn after curves for legibility)
    if (distMarkers.length > 0) {
      ctx.save();
      ctx.font = "600 10px " + COLORS.fontMono;
      const placedDistPills = [];
      distMarkers.forEach(function (dm) {
        if (!isFiniteNum(dm.r) || dm.r < rMin || dm.r > rMax) return;
        const pw = ctx.measureText(dm.lbl).width + 8;
        const ph = 14;
        const px = Math.max(plotX + 2, Math.min(plotX + plotW - pw - 2, Math.round(xOf(dm.r) - pw / 2)));
        let py = plotY + 6;
        let guard = 0;
        while (guard < 6) {
          let collided = false;
          for (let pi = 0; pi < placedDistPills.length; pi++) {
            const prev = placedDistPills[pi];
            if (Math.abs(py - prev.y) < ph + 2 && !(px + pw + 3 <= prev.x || px >= prev.x + prev.w + 3)) {
              collided = true;
              break;
            }
          }
          if (!collided) break;
          py += 16;
          guard++;
        }
        py = Math.min(plotY + plotH - ph - 2, py);
        placedDistPills.push({ x: px, y: py, w: pw });

        ctx.fillStyle = "rgba(6, 7, 8, 0.86)";
        ctx.fillRect(px, py, pw, ph);
        ctx.strokeStyle = dm.col;
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, pw, ph);
        ctx.fillStyle = dm.col;
        ctx.textAlign = "left";
        ctx.fillText(dm.lbl, px + 4, py + 10.5);
      });
      ctx.restore();
    }

    // Hover crosshair on curve
    if (curveHoverIdx >= 0 && curveHoverIdx < curve.length) {
      const pt = curve[curveHoverIdx];
      const cx = Math.round(xOf(pt.rate)) + 0.5;
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(cx, plotY);
      ctx.lineTo(cx, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = COLORS.cyan;
      ctx.beginPath();
      ctx.arc(cx, yProb(pt.p_fill), 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = COLORS.accent;
      ctx.beginPath();
      ctx.arc(cx, yEr(pt.expected_return), 3.5, 0, Math.PI * 2);
      ctx.fill();

      // X-axis crosshair rate badge
      ctx.save();
      ctx.font = "700 10.5px " + COLORS.fontMono;
      const rateTag = pt.rate.toFixed(2) + "%";
      const tagW = ctx.measureText(rateTag).width + 10;
      const tagH = 16;
      const tagX = Math.max(plotX, Math.min(plotX + plotW - tagW, Math.round(cx - tagW / 2)));
      const tagY = plotY + plotH + 3;
      ctx.fillStyle = COLORS.accent;
      ctx.fillRect(tagX, tagY, tagW, tagH);
      ctx.fillStyle = "#000000";
      ctx.textAlign = "center";
      ctx.fillText(rateTag, tagX + tagW / 2, tagY + 12);
      ctx.restore();

      els.curveReadout.textContent =
        "r=" + pt.rate.toFixed(2) + "% | P(fill)=" + (pt.p_fill * 100).toFixed(1) + "% | E[R]=" + pt.expected_return.toFixed(2) + "%/年";
    } else if (dist) {
      els.curveReadout.textContent =
        "藍 P(fill) | 橘 E[R] | μ=" + dist.mean.toFixed(2) + "% (n=" + dist.count + ")";
    } else {
      els.curveReadout.textContent =
        "藍 P(fill) | 橘 E[R]";
    }
  }

  // =========================================================================
  // RENDER KPI STRIP, STRATEGIES & MULTI-HORIZON TABLE
  // =========================================================================
  function renderHorizonViews() {
    if (!currentInference || !currentInference.available) return;
    const hData = (currentInference.horizons || {})[activeHorizon];
    const stance = (currentInference.stance_overlap || {})[activeHorizon];
    const ms = currentInference.market_summary || {};

    els.horizonBtns.forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-horizon") === activeHorizon);
    });

    els.kpiHorizonBadge.textContent = activeHorizon + "D";
    els.stanceHorizonTag.textContent = "H = " + activeHorizon + "D";

    if (hData) {
      els.kpiRStar.textContent = fmtRate(hData.optimal_rate_pct, 2);
      if (
        isFiniteNum(hData.unadjusted_r_star) &&
        isFiniteNum(hData.rate_haircut) &&
        hData.rate_haircut < 0.999
      ) {
        els.kpiHaircutDelta.textContent =
          "原 " + hData.unadjusted_r_star.toFixed(2) + "% ×" + Math.round(hData.rate_haircut * 100) + "%";
      } else {
        els.kpiHaircutDelta.textContent = "100% 無折扣";
      }

      const fillAtStar = stance && stance.overlap
        ? stance.overlap.clearing_prob_at_r_star
        : hData.optimal_fill_rate;
      els.kpiFillProb.textContent = fmtProb(fillAtStar);
      els.kpiPredRate.textContent = isFiniteNum(hData.predicted_rate_pct)
        ? "條件預測 " + hData.predicted_rate_pct.toFixed(2) + "%"
        : "";
      els.kpiExpRet.textContent = fmtEr(hData.expected_return_max);
      els.stanceEqTag.textContent = "r* " + fmtRate(hData.optimal_rate_pct, 2) + " | P " + fmtProb(fillAtStar);

      const s = hData.strategies || {};
      const cons = s.conservative || {};
      const bal = s.balanced || {};
      const agg = s.aggressive || {};
      els.cardRateConservative.textContent = fmtRate(cons.recommended_rate_pct, 2);
      els.cardFillConservative.textContent = fmtProb(cons.expected_fill_rate);
      els.cardErConservative.textContent = fmtEr(cons.expected_return);

      els.cardRateBalanced.textContent = fmtRate(bal.recommended_rate_pct, 2);
      els.cardFillBalanced.textContent = fmtProb(bal.expected_fill_rate);
      els.cardErBalanced.textContent = fmtEr(bal.expected_return);

      els.cardRateAggressive.textContent = fmtRate(agg.recommended_rate_pct, 2);
      els.cardFillAggressive.textContent = fmtProb(agg.expected_fill_rate);
      els.cardErAggressive.textContent = fmtEr(agg.expected_return);
    }

    if (stance && stance.overlap) {
      const ov = stance.overlap;
      if (isFiniteNum(ov.overlap_low) && isFiniteNum(ov.overlap_high)) {
        els.kpiOverlapZone.textContent = ov.overlap_low.toFixed(2) + "%–" + ov.overlap_high.toFixed(2) + "%";
        els.kpiOverlapWidth.textContent = "Δ " + ov.overlap_width.toFixed(2) + "%";
        els.overlapStatusBadge.textContent =
          "重疊 " + ov.overlap_low.toFixed(2) + "%–" + ov.overlap_high.toFixed(2) + "%";
      } else {
        els.kpiOverlapZone.textContent = "無重疊";
        els.kpiOverlapWidth.textContent = "DISJOINT";
        els.overlapStatusBadge.textContent = "雙方暫無重疊";
      }
    }

    els.kpiAsOfDate.textContent = ms.as_of_date || currentInference.as_of_date || "--";
    const closeStr = isFiniteNum(ms.latest_close) ? fmtNum(ms.latest_close, 2) : "--";
    const volStr = isFiniteNum(ms.volatility_20d_pct) ? ms.volatility_20d_pct.toFixed(1) + "%" : "--";
    els.kpiCloseVol.textContent = closeStr + " / " + volStr;

    const daysTxt = isFiniteNum(ms.days_since_last_trade) ? "距上次 " + ms.days_since_last_trade.toFixed(0) + "日" : "--";
    els.kpiDaysSince.textContent = daysTxt;
    els.kpiVwapActive.textContent =
      fmtRate(ms.last_valid_vwap_rate, 2) + " / " + fmtProb(ms.sbl_active_ratio_20d);

    // Highlight active row in collapsible table
    if (els.horizonsTableBody) {
      const trs = els.horizonsTableBody.querySelectorAll("tr");
      trs.forEach(function (tr) {
        tr.classList.toggle("is-active-row", tr.getAttribute("data-horizon-row") === activeHorizon);
      });
    }

    renderHistoryChart();
    renderOverlapBar();
    renderClearingCurve();
  }

  function renderHorizonsTable(data) {
    const tbody = els.horizonsTableBody;
    if (!tbody) return;
    tbody.textContent = "";
    const horizons = data.horizons || {};
    const stances = data.stance_overlap || {};

    HORIZON_ORDER.forEach(function (hKey) {
      const h = horizons[hKey];
      if (!h) return;
      const st = stances[hKey];
      const ov = st && st.overlap ? st.overlap : null;
      const s = h.strategies || {};

      const tr = document.createElement("tr");
      tr.setAttribute("data-horizon-row", hKey);
      if (hKey === activeHorizon) tr.classList.add("is-active-row");
      tr.style.cursor = "pointer";
      tr.addEventListener("click", function () {
        activeHorizon = hKey;
        curveHoverIdx = -1;
        renderHorizonViews();
      });

      const ovTxt = ov && isFiniteNum(ov.overlap_low) && isFiniteNum(ov.overlap_high)
        ? ov.overlap_low.toFixed(2) + "%–" + ov.overlap_high.toFixed(2) + "%"
        : "無重疊";

      const cells = [
        hKey + "D (" + (h.model_lookback_days ? "L=" + h.model_lookback_days + "d" : "--") + ")",
        fmtRate(h.predicted_rate_pct, 2),
        fmtRate(h.optimal_rate_pct, 2),
        fmtRate(h.unadjusted_r_star, 2),
        fmtProb(ov ? ov.clearing_prob_at_r_star : h.optimal_fill_rate),
        fmtEr(h.expected_return_max),
        ovTxt,
        fmtRate(s.conservative && s.conservative.recommended_rate_pct, 2) + " / " + fmtProb(s.conservative && s.conservative.expected_fill_rate),
        fmtRate(s.balanced && s.balanced.recommended_rate_pct, 2) + " / " + fmtProb(s.balanced && s.balanced.expected_fill_rate),
        fmtRate(s.aggressive && s.aggressive.recommended_rate_pct, 2) + " / " + fmtProb(s.aggressive && s.aggressive.expected_fill_rate),
      ];

      cells.forEach(function (txt, idx) {
        const td = document.createElement("td");
        td.textContent = txt;
        if (idx === 2) td.className = "accent-val";
        if (idx === 4) td.className = "cyan-val";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function renderInference(data) {
    currentInference = data;
    historyHoverIdx = -1;
    curveHoverIdx = -1;

    if (els.modelVersionTag) els.modelVersionTag.textContent = "MODEL: " + (data.model_version || "--");
    if (els.inferenceAtTag) els.inferenceAtTag.textContent = "AT: " + (data.inference_at ? String(data.inference_at).replace("T", " ").slice(0, 19) + "Z" : "--");
    els.chartSymbolTag.textContent = data.symbol || "--";
    if (els.targetSymbolDisplay) els.targetSymbolDisplay.textContent = data.symbol || "--";

    rebuildAggregatedHistory(true);

    const srcStr = formatSources(data.source);
    if (els.sourceAttribution) {
      els.sourceAttribution.textContent =
        "標的 " + (data.symbol || "--") + " | 基準日 " + (data.as_of_date || "--") +
        " | 折扣 " + Math.round((data.rate_haircut || 1) * 100) + "%" +
        (srcStr ? " | " + srcStr : "");
    }

    if (!data.available) {
      const level = data.status === "error" ? "error" : "unavailable";
      setTargetStatus(
        data.status === "error" ? "error" : "updating",
        data.status === "error" ? "更新失敗" : "無推論資料"
      );
      setStatus(
        level,
        data.status === "error" ? "ERROR" : "NO SBL",
        (data.symbol || "") + " 無法產出借券推論",
        data.reason || "查無有效資料。",
        srcStr
      );
      if (els.horizonsTableBody) els.horizonsTableBody.textContent = "";
      renderHistoryChart();
      renderOverlapBar();
      renderClearingCurve();
      return;
    }

    setTargetStatus("ready", "已更新 · 基準日 " + (data.as_of_date || "--"));

    if (data.status === "partial" || (Array.isArray(data.warnings) && data.warnings.length > 0)) {
      const warnMsg = data.reason || data.warnings.join("；");
      setStatus("partial", "PARTIAL", data.symbol + " 部分資料降級或滯後", warnMsg, srcStr);
    } else {
      hideStatus();
    }

    renderHorizonsTable(data);
    renderHorizonViews();
  }

  // =========================================================================
  // API CALLS (READ-ONLY: /api/health, /api/quote, /api/infer)
  // =========================================================================
  async function checkHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      const data = await res.json();
      if (data.ok && data.model_ready) {
        els.navHealthLed.className = "nav-health-led ok";
        els.navHealthText.textContent = "MODEL READY";
      } else if (data.ok) {
        els.navHealthLed.className = "nav-health-led warn";
        els.navHealthText.textContent = "LAZY LOAD";
      } else {
        els.navHealthLed.className = "nav-health-led err";
        els.navHealthText.textContent = "OFFLINE";
      }
    } catch (_) {
      els.navHealthLed.className = "nav-health-led err";
      els.navHealthText.textContent = "DISCONNECTED";
    }
  }

  async function fetchQuote(symbol) {
    try {
      const res = await fetch("/api/quote?symbol=" + encodeURIComponent(symbol), { cache: "no-store" });
      if (!res.ok) return;
      const q = await res.json();
      if (!q.available) {
        els.activeQuoteBar.textContent = symbol + " QUOTE N/A";
        return;
      }
      const sign = isFiniteNum(q.chg) && q.chg > 0 ? "+" : "";
      const chgTxt = isFiniteNum(q.chg) && isFiniteNum(q.chgPct)
        ? " " + sign + q.chg.toFixed(2) + " (" + sign + q.chgPct.toFixed(2) + "%)"
        : "";
      const quoteStr = fmtNum(q.spot, 2) + chgTxt;
      const dirCls = isFiniteNum(q.chg) ? (q.chg > 0 ? "up" : (q.chg < 0 ? "down" : "")) : "";
      els.activeQuoteBar.textContent = q.symbol + " " + quoteStr;
      els.activeQuoteBar.className = "active-quote mono " + dirCls;
      if (els.targetQuoteDisplay) {
        els.targetQuoteDisplay.textContent = quoteStr;
        els.targetQuoteDisplay.className = "target-quote mono " + dirCls;
      }
    } catch (_) {
      /* non-fatal quote failure */
    }
  }

  async function runQuery(rawSymbol) {
    const sym = String(rawSymbol || "").trim().toUpperCase();
    if (!sym || busy) return;
    busy = true;
    syncInputPrompt();
    els.submitBtn.disabled = true;
    els.input.value = sym;
    if (els.targetSymbolDisplay) els.targetSymbolDisplay.textContent = sym;
    if (els.targetQuoteDisplay) {
      els.targetQuoteDisplay.textContent = "";
      els.targetQuoteDisplay.className = "target-quote mono";
    }
    setTargetStatus("updating", "更新中…");
    els.activeQuoteBar.textContent = sym + " 更新中…";
    els.activeQuoteBar.className = "active-quote mono";

    const haircut = getSelectedHaircut();
    try {
      const [inferRes] = await Promise.all([
        fetch("/api/infer?symbol=" + encodeURIComponent(sym) + "&haircut=" + encodeURIComponent(haircut), { cache: "no-store" }),
        fetchQuote(sym),
      ]);
      const data = await inferRes.json();
      renderInference(data);
      checkHealth();
    } catch (err) {
      setTargetStatus("error", "更新失敗");
      setStatus("error", "NET ERR", "連線失敗", String(err), "");
    } finally {
      busy = false;
      els.submitBtn.disabled = false;
      syncInputPrompt();
    }
  }

  // =========================================================================
  // INTERACTIVE CANVAS EVENTS & CONTROLS
  // =========================================================================
  els.historyCanvas.addEventListener("mousedown", function (ev) {
    if (ev.button !== 0 || aggregatedHistory.length === 0) return;
    const rect = els.historyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const g = computeHistoryGeometry(rect.width, rect.height);
    if (mx < g.plotX || mx > g.plotX + g.plotW) return;
    isDraggingChart = true;
    dragStartX = ev.clientX;
    dragStartViewStart = viewStart;
    els.historyCanvas.classList.add("is-dragging");
  });

  window.addEventListener("mousemove", function (ev) {
    if (!isDraggingChart || aggregatedHistory.length === 0) return;
    const rect = els.historyCanvas.getBoundingClientRect();
    const g = computeHistoryGeometry(rect.width, rect.height);
    const stepX = g.plotW / Math.max(1, viewCount);
    const deltaX = ev.clientX - dragStartX;
    if (Math.abs(deltaX) > 3) {
      historyHoverIdx = -1;
    }
    const deltaBars = Math.round(-deltaX / Math.max(1, stepX));
    const maxStart = Math.max(0, aggregatedHistory.length - viewCount);
    const nextStart = Math.max(0, Math.min(maxStart, dragStartViewStart + deltaBars));
    if (nextStart !== viewStart) {
      viewStart = nextStart;
      renderHistoryChart();
    }
  });

  window.addEventListener("mouseup", function () {
    if (!isDraggingChart) return;
    isDraggingChart = false;
    els.historyCanvas.classList.remove("is-dragging");
  });

  els.historyCanvas.addEventListener("wheel", function (ev) {
    if (aggregatedHistory.length === 0) return;
    ev.preventDefault();
    const rect = els.historyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const g = computeHistoryGeometry(rect.width, rect.height);
    const ratio = (mx - g.plotX) / Math.max(1, g.plotW);
    const factor = ev.deltaY < 0 ? 0.82 : 1.22;
    zoomHistoryChart(factor, ratio);
  }, { passive: false });

  els.historyCanvas.addEventListener("dblclick", function () {
    if (aggregatedHistory.length === 0) return;
    viewStart = 0;
    viewCount = aggregatedHistory.length;
    historyHoverIdx = -1;
    renderHistoryChart();
  });

  els.historyCanvas.addEventListener("mousemove", function (ev) {
    if (isDraggingChart || aggregatedHistory.length === 0) return;
    clampViewport();
    const visLen = Math.min(viewCount, Math.max(0, aggregatedHistory.length - viewStart));
    if (visLen === 0) return;
    const rect = els.historyCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const g = computeHistoryGeometry(rect.width, rect.height);
    if (mx < g.plotX || mx > g.plotX + g.plotW) {
      if (historyHoverIdx !== -1) {
        historyHoverIdx = -1;
        renderHistoryChart();
      }
      return;
    }
    const idx = Math.max(0, Math.min(visLen - 1, Math.floor(((mx - g.plotX) / g.plotW) * visLen)));
    if (idx !== historyHoverIdx) {
      historyHoverIdx = idx;
      renderHistoryChart();
    }
  });

  els.historyCanvas.addEventListener("mouseleave", function () {
    if (!isDraggingChart && historyHoverIdx !== -1) {
      historyHoverIdx = -1;
      renderHistoryChart();
    }
  });

  els.timeframeBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const tf = btn.getAttribute("data-timeframe");
      if (!tf || tf === activeTimeframe) return;
      activeTimeframe = tf;
      els.timeframeBtns.forEach(function (b) {
        b.classList.toggle("active", b.getAttribute("data-timeframe") === activeTimeframe);
      });
      historyHoverIdx = -1;
      rebuildAggregatedHistory(true);
      renderHistoryChart();
    });
  });

  if (els.chartZoomInBtn) {
    els.chartZoomInBtn.addEventListener("click", function () {
      zoomHistoryChart(0.75, 0.7);
    });
  }
  if (els.chartZoomOutBtn) {
    els.chartZoomOutBtn.addEventListener("click", function () {
      zoomHistoryChart(1.33, 0.5);
    });
  }
  if (els.chartZoomResetBtn) {
    els.chartZoomResetBtn.addEventListener("click", function () {
      viewStart = 0;
      viewCount = aggregatedHistory.length;
      historyHoverIdx = -1;
      renderHistoryChart();
    });
  }

  els.clearingCurveCanvas.addEventListener("mousemove", function (ev) {
    const stance = currentInference && currentInference.stance_overlap ? currentInference.stance_overlap[activeHorizon] : null;
    const curve = stance && Array.isArray(stance.curve) ? stance.curve : [];
    if (curve.length < 2) return;
    const rect = els.clearingCurveCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const plotW = Math.max(40, rect.width - CURVE_PAD.left - CURVE_PAD.right);
    if (mx < CURVE_PAD.left || mx > CURVE_PAD.left + plotW) {
      if (curveHoverIdx !== -1) {
        curveHoverIdx = -1;
        renderClearingCurve();
      }
      return;
    }
    const rMin = curve[0].rate;
    const rMax = curve[curve.length - 1].rate;
    const targetR = rMin + ((mx - CURVE_PAD.left) / plotW) * (rMax - rMin);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < curve.length; i++) {
      const dist = Math.abs(curve[i].rate - targetR);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    if (bestIdx !== curveHoverIdx) {
      curveHoverIdx = bestIdx;
      renderClearingCurve();
    }
  });

  els.clearingCurveCanvas.addEventListener("mouseleave", function () {
    if (curveHoverIdx !== -1) {
      curveHoverIdx = -1;
      renderClearingCurve();
    }
  });

  els.form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    runQuery(els.input.value);
  });

  els.input.addEventListener("input", syncInputPrompt);

  els.quickBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const sym = btn.getAttribute("data-quick-symbol");
      if (sym) runQuery(sym);
    });
  });

  if (els.haircutSelect) {
    els.haircutSelect.addEventListener("change", function () {
      if (els.input.value.trim()) runQuery(els.input.value);
    });
  }

  els.horizonBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const h = btn.getAttribute("data-horizon");
      if (h && h !== activeHorizon) {
        activeHorizon = h;
        curveHoverIdx = -1;
        renderHorizonViews();
      }
    });
  });

  let resizeTimer = null;
  function redrawAllCharts() {
    renderHistoryChart();
    renderOverlapBar();
    renderClearingCurve();
  }
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(redrawAllCharts, 60);
  });
  if (typeof ResizeObserver === "function") {
    const historyWrap = document.getElementById("historyCanvasWrap");
    if (historyWrap) {
      const ro = new ResizeObserver(function () {
        if (currentInference) redrawAllCharts();
      });
      ro.observe(historyWrap);
    }
  }

  // Initial boot
  checkHealth();
  syncInputPrompt();
})();
