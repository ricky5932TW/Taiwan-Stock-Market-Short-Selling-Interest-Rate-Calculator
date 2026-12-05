---
gsd_state_version: "1.0"
current_phase: 04
current_phase_name: 雙重論證視覺化與撰文交接包
status: complete
stopped_at: Phase 4 complete — all 3 waves executed, EVAL-01/EVAL-02/EVAL-03 implemented, research/ handoff package produced
last_updated: "2026-12-06T00:38:00Z"
last_activity: 2026-12-06
last_activity_desc: Phase 4 executed — Wave 1 EVAL-01 model validity empirical suite (Walk-Forward vs baselines, Pinball loss heatmap, calibration/PIT, feature attribution), Wave 2 EVAL-02 cross-horizon math & viz (survival term structure, Pareto frontier, Information Decay, cross-horizon violation), Wave 3 EVAL-03 structured handoff package (sections/, tables/, figures/, discussion.md, README.md)
state_head: HEAD
progress:
  total_phases: 5
  completed_phases: 4
  total_plans: 11
  completed_plans: 11
  percent: 80
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-12-04)

**Core value:** 以可驗證的實證研究（證明模型確實學到有效訊號、並從數學與視覺化釐清跨週期關係）為基礎，在雙向借券市場中為出借人找到「提高成交機率」與「最大化利息收益」的最佳平衡點，並落地為開箱即用的個股即時利率推論系統。
**Current focus:** Phase 01 — 資料管線與特徵工程

## Current Position

Phase: 03 (雙向借券博弈與最佳利率演算法) — COMPLETE
Plan: 3 of 3
Status: Phase complete — all waves executed, hazard rate model + optimal rates exported
Last activity: 2026-12-06 — Phase 3 execution complete (3 waves: GAME-01 hazard rate, GAME-02 expected return optimizer + quantile strategies, GAME-01+02 Walk-Forward backtest)

Progress: [██████████] 60%

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: - min
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

*Updated after each plan completion*
**Per-Plan Metrics:**

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|
| Phase 01-data-pipeline P01 | 15min | 3 tasks | 10 files |
| Phase 01-data-pipeline P02 | 22min | 3 tasks | 5 files |
| Phase 01 P03 | 14min | 3 tasks | 7 files |
| Phase 01 P04 (gap closure) | ~20min | 2 tasks | 3 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- [Init]: 研究資料鎖定台股全市場近 3 年證交所借券成交資料與免費報價 API，限制於 Discussion 明確說明
- [Init]: 雙向借券博弈採跨週期風險函數成交機率與空置機會成本期望收益目標函數
- [Init]: 僅產出結構化研究內文素材與圖表交接包，不直接撰寫完稿文章
- [Init]: 系統端 v1 復用 `投資決策平台` UI/UX 與接口，僅載入已訓練模型做即時推論（不含介面訓練）
- [Phase 01]: Use TWSE rwd/zh/lending/t13sa710 with stdlib urllib.request, retry/backoff, and atomic disk cache
- [Phase 01]: Preserve raw SBL rate outliers outside [0.01%, 20.0%] with rate_outlier_flag and has_rate_outlier audit columns (D-03)
- [Phase 01]: Leave target_max_rate_H and target_vwap_rate_H as NaN when target_has_fill_H == 0 (D-05)
- [Phase 01]: Configure pytest --basetemp=.pytest_cache/tmp in pyproject.toml to avoid Windows Temp symlink PermissionError
- [Phase 01]: Use TPEx sblTrans endpoint with ROC YYY/MM/DD date conversion on shared canonical SBL schema
- [Phase 01]: Prefer market hint (.TW/.TWO) in Yahoo OHLCV with 400-day warm-up and FinMind -> TWSE/TPEx margin fallback with data_source provenance
- [Phase 01]: Enforce non-destructive outlier flagging and 100% raw cache traceability in run_quality_gate
- [Phase 01]: Keep build_symbol_features stateless per-symbol and delegate build_panel_features per symbol for bit-identical training-serving parity
- [Phase 01]: Gate run_full_pipeline on run_leakage_audit before writing features_targets.parquet and calibrate 60-day SBL liquidity tiers empirically via p25/p75 quantiles
- [Phase 01 Gap G-01-1]: Harden _http_get_json_with_retry with 307/302 redirect handling, content-type validation, exponential backoff+jitter, and circuit breaker (max_daily_requests=100)

### Pending Todos

None yet.

### Blockers/Concerns

None yet.

## Deferred Items

| Category | Item | Status | Deferred At | Milestone |
|----------|------|--------|-------------|-----------|
| *(none)* | | | | |

## Session Continuity

Last session: 2026-12-05T06:57:45.835Z
Stopped at: Completed 01-03-PLAN.md
Resume file: None
