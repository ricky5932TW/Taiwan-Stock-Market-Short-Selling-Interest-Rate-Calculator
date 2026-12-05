---
phase: 01-data-pipeline
verified: 2026-12-05T07:19:20Z
status: human_needed
score: 13/13 must-haves verified
covered_files:
  - .gitignore
  - .planning/phases/01-data-pipeline/01-01-PLAN.md
  - .planning/phases/01-data-pipeline/01-01-SUMMARY.md
  - .planning/phases/01-data-pipeline/01-02-PLAN.md
  - .planning/phases/01-data-pipeline/01-02-SUMMARY.md
  - .planning/phases/01-data-pipeline/01-03-PLAN.md
  - .planning/phases/01-data-pipeline/01-03-SUMMARY.md
  - pyproject.toml
  - src/sbl_calc/__init__.py
  - src/sbl_calc/cache.py
  - src/sbl_calc/config.py
  - src/sbl_calc/data/market_fetcher.py
  - src/sbl_calc/data/quality_gate.py
  - src/sbl_calc/data/sbl_fetcher.py
  - src/sbl_calc/features/builder.py
  - src/sbl_calc/features/leakage_audit.py
  - src/sbl_calc/features/targets.py
  - src/sbl_calc/pipeline.py
  - src/sbl_calc/splits/__init__.py
  - src/sbl_calc/splits/walk_forward.py
  - tests/test_features_and_splits.py
  - tests/test_ingestion_and_quality.py
  - tests/test_tracer_e2e.py
covered_digest: "v4:sha256:559656899d58fb1e5bcc9631f491220da231ab2b5b438f514aa3899797e9d18e"
behavior_unverified: 0
overrides_applied: 0
human_verification:
  - test: "Run live upstream smoke test against TWSE, TPEx, Yahoo Finance, and FinMind endpoints (e.g., opt-in tests/test_tracer_e2e.py::test_tracer_slice_live_smoke and a short-window python -m sbl_calc.pipeline run without --offline-cache-only)."
    expected: "Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors."
    why_human: "All 23 automated pytest cases run offline against mocked/fixture payloads (test_tracer_slice_live_smoke was skipped); external service integration, live JSON schema stability, and per-IP rate-limit behavior cannot be proven offline."
---

# Phase 01: 資料管線與特徵工程 Verification Report

**Phase Goal:** 建立台股全市場近 3 年證交所借券成交資料與免費報價 API（融資餘額、股價、波動率）擷取、清理、嚴格時間對齊與多回看窗口特徵／Walk-Forward 切分管線。
**Verified:** 2026-12-05T07:19:20Z
**Status:** human_needed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | PyPI packages `pandas`, `pyarrow`, and `pytest` are explicitly verified by the user before installation into `.venv` | ✓ VERIFIED | `pyproject.toml` declares `numpy>=2.0`, `pandas>=2.2`, `pyarrow>=18.0`, `pytest>=8.0`; `.venv\Scripts\python.exe -m pytest tests/ -v` runs cleanly (`23 passed, 1 skipped`); Plan 01-01 Task 1 human checkpoint recorded as approved. |
| 2 | Running the tracer pipeline for symbol `2330` over a short recent window fetches and caches raw SBL, Yahoo OHLCV, and FinMind margin responses atomically and emits non-empty aligned Parquet and JSON summary artifacts | ✓ VERIFIED | `run_tracer_slice()` in `src/sbl_calc/pipeline.py` (L208–L341) wires `fetch_yahoo_daily_bars`, `fetch_sbl_day_twse`, `aggregate_sbl_daily`, `fetch_finmind_stock_margin`, `fetch_finmind_market_margin`, `_align_symbol_sources`, `build_symbol_features`, `attach_horizon_targets`, `compute_embargoed_split`, and atomic Parquet/JSON writes; verified by `tests/test_tracer_e2e.py::test_tracer_slice_e2e_offline`. |
| 3 | Interrupted or parallel cache writes use temp-file plus atomic `os.replace` so no partial or corrupt JSON/Parquet files persist on disk | ✓ VERIFIED | `src/sbl_calc/cache.py` implements `_sibling_tmp_path`, `_atomic_replace` (with Windows `PermissionError` retry), `atomic_write_json` (with `fsync`), `atomic_write_parquet`, and `validate_symbol_key`/`safe_cache_path` traversal guards; verified by `test_atomic_cache_and_key_validation` and `test_concurrent_backfill_market_data_atomic_cache_and_ledger`. |
| 4 | Tracer pipeline enforces zero-leakage alignment (features use `<= t` data only) and preserves `NaN` rate targets when `target_has_fill_H == 0` | ✓ VERIFIED | `build_symbol_features()` strips `target_*` columns and uses strictly causal rolling/shift/ffill ops; `attach_horizon_targets()` leaves `target_max_rate_H`/`target_vwap_rate_H` as `NaN` when `target_has_fill_H == 0`; verified by `test_zero_leakage_causality` and `test_tracer_slice_e2e_offline`. |
| 5 | Full-market TWSE and TPEx SBL transaction ingestion covers a 3-year historical date range, tags `market` (`TWSE`/`TPEx`) and `asset_type` (`stock`/`ETF`), and produces daily aggregated metrics (`vwap_rate`, `max_rate`, `min_rate`, `median_rate`, `p75_rate`, `p90_rate`, `total_shares`, `trade_count`) without synthesizing zero-trade days (ROADMAP SC-1) | ✓ VERIFIED | `src/sbl_calc/data/sbl_fetcher.py` implements `fetch_sbl_day_twse`, `fetch_sbl_day_tpex` (ROC conversion via `to_roc_date`), `classify_asset_type`, `aggregate_sbl_daily`, and resumable `backfill_sbl_range`; verified by 4 SBL tests in `tests/test_ingestion_and_quality.py`. |
| 6 | Full-market Yahoo Finance OHLCV (`.TW`/`.TWO`) and FinMind stock/market margin ingestion caches raw responses locally, supports TWSE/TPEx fallback cross-checking, and resumes cleanly after interruption without re-fetching completed cache keys (ROADMAP SC-2) | ✓ VERIFIED | `src/sbl_calc/data/market_fetcher.py` implements market-hint `fetch_yahoo_daily_bars` (`400`-day warm-up), `fetch_finmind_stock_margin`, `fetch_finmind_market_margin`, `fetch_margin_with_fallback` (`finmind` -> `twse_fallback`/`tpex_fallback` provenance), and `backfill_market_data`; verified in `tests/test_ingestion_and_quality.py`. |
| 7 | Concurrent or interrupted ingestion runs produce atomic cache updates and consistent checkpoint ledgers without corrupting Parquet or JSON files | ✓ VERIFIED | `src/sbl_calc/data/market_fetcher.py` uses `_path_lock`, `_get_shared_ledger`, and `ThreadPoolExecutor` with `CacheCheckpointLedger` + `_atomic_replace`; verified by `test_concurrent_backfill_market_data_atomic_cache_and_ledger`. |
| 8 | Data Quality and Anti-Fake Gate validates rate bounds (`0.01%` to `20%`), strictly positive shares, and Taiwan trading calendar alignment, flags extreme outliers without silently overwriting raw values, and emits a per-source missingness and anomaly JSON report with raw cache traceability (ROADMAP SC-1) | ✓ VERIFIED | `src/sbl_calc/data/quality_gate.py` implements `validate_sbl_records`, `build_taiwan_trading_calendar`, `align_to_trading_calendar`, and `run_quality_gate` writing `data_quality_report.json` with `is_rate_outlier` / `is_rate_out_of_bounds` flags and 100% raw cache file existence checks; verified by 3 quality gate tests in `tests/test_ingestion_and_quality.py`. |
| 9 | Multi-window feature engineering computes `5/20/60/120/240` trading-day SBL, price volatility (annualized realized vol, Parkinson, ATR, returns), and margin features using shared pure functions usable identically in batch research and Phase 5 single-symbol online inference (ROADMAP SC-3) | ✓ VERIFIED | `src/sbl_calc/features/builder.py` implements stateless `build_symbol_features`, `build_panel_features` (delegating per symbol), and `list_feature_columns` covering all 5 windows; verified by `test_feature_builder_all_five_windows_and_values` and `test_batch_vs_single_symbol_feature_parity`. |
| 10 | Multi-horizon target generation computes `target_max_rate_H`, `target_vwap_rate_H`, `target_has_fill_H`, and `target_total_shares_H` for `H in {1, 3, 5, 20}` over `(t+1..t+H)`, setting `target_has_fill_H = 0` and preserving `NaN` rate targets whenever zero SBL trades occur in the future window (ROADMAP SC-3) | ✓ VERIFIED | `src/sbl_calc/features/targets.py` implements `attach_horizon_targets` and `list_target_columns` with `NaN` rate preservation on zero-fill windows and incomplete trailing horizons; verified by `test_attach_horizon_targets_multi_horizon_and_nan_preservation`. |
| 11 | Automated Zero-Leakage Auditor proves perturbation invariance (mutating rows `> t` leaves features at `<= t` bit-identical) and verifies zero pre-split global scaling or imputation leakage (ROADMAP SC-2) | ✓ VERIFIED | `src/sbl_calc/features/leakage_audit.py` implements `run_leakage_audit` checking future-perturbation invariance, stateless single-symbol parity, target column isolation, and D-05 zero-fill target invariants; verified by positive and negative tests in `tests/test_features_and_splits.py`. |
| 12 | Walk-Forward splitter supports Expanding Window (default) and configurable Rolling Window modes, enforces `embargo_days >= 20` trading days between every fold's train end and validation start, and persists deterministic split indices for Phases 2–4 (ROADMAP SC-3) | ✓ VERIFIED | `src/sbl_calc/splits/walk_forward.py` implements `WalkForwardFold`, `generate_walk_forward_splits` (rejecting `embargo_days < max_horizon`), `save_walk_forward_splits`, and `load_walk_forward_splits`; verified by `test_walk_forward_splits_expanding_rolling_and_embargo_enforcement` and `test_walk_forward_splits_save_and_load_roundtrip`. |
| 13 | Full-market CLI pipeline materializes cleaned Parquet feature/target matrices, deterministic Walk-Forward split indices, empirical 60-day liquidity-tier EDA statistics, and JSON schema/audit summaries atomically | ✓ VERIFIED | `src/sbl_calc/pipeline.py` implements `compute_liquidity_eda_summary`, `run_full_pipeline` (gating Parquet write on `audit_result.passed`), `build_arg_parser`, and `main`; verified by `test_run_full_pipeline_offline_end_to_end_and_leakage_abort`, `test_pipeline_cli_help_and_arg_parser`, and live `--help` CLI execution. |

**Score:** 13/13 truths verified (0 present, behavior-unverified)

### Prohibitions Verification

All `must_haves.prohibitions` across Plans 01-01, 01-02, and 01-03 were checked against the codebase:

| Prohibition | Enforcement Evidence | Status |
|-------------|----------------------|--------|
| MUST NOT synthesize/interpolate lending rates on zero-trade days or silently overwrite extreme rate outliers | `aggregate_sbl_daily` emits rows only for traded symbol-dates; `_align_symbol_sources` and `align_to_trading_calendar` keep zero-trade rates `NaN`; `validate_sbl_records` flags `is_rate_outlier`/`is_rate_out_of_bounds` without mutating raw rates. | ✓ ENFORCED |
| MUST NOT leak post-`t` future information or global scaling/imputation into day `t` features | `build_symbol_features` is strictly causal (`<= t`) and stateless; `run_leakage_audit` tests future-perturbation invariance and stateless parity and aborts `run_full_pipeline` on failure. | ✓ ENFORCED |
| MUST NOT fill zero-trade future horizon rate targets with `0%` or carry-forward values | `attach_horizon_targets` leaves `target_max_rate_H` and `target_vwap_rate_H` as `NaN` when `target_has_fill_H == 0`; enforced by Check 4 of `run_leakage_audit`. | ✓ ENFORCED |
| MUST NOT drop or hide missingness or anomalous records from the quality report | `run_quality_gate` counts every dropped/flagged category (`dropped_non_positive_shares`, `dropped_non_finite`, `dropped_invalid_symbol`, `dropped_missing_cache_path`, calendar misalignments, untraceable rows, outliers) and per-source missingness in `data_quality_report.json`. | ✓ ENFORCED |
| MUST NOT compute training and Phase 5 online inference features through divergent code paths | `build_panel_features` delegates per symbol strictly to `build_symbol_features`; bit-identical parity proven by `test_batch_vs_single_symbol_feature_parity`. | ✓ ENFORCED |

### Required Artifacts

All `gsd-tools query verify.artifacts` checks exited `0` (01-01: 5/5, 01-02: 4/4, 01-03: 6/6) and every implementation file was inspected directly:

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `pyproject.toml` | Python >=3.12 config, `pandas`/`pyarrow`/`numpy`/`pytest`, `src` layout | ✓ VERIFIED | 35 lines; declares `sbl-calc`, dependencies, and pytest config. |
| `.gitignore` | Excludes `.venv/`, caches, `data/raw/`, `data/processed/`, `*.parquet` | ✓ VERIFIED | 23 lines; all required patterns present. |
| `src/sbl_calc/config.py` | Immutable `PipelineConfig` with `(5,20,60,120,240)`, `(1,3,5,20)`, `embargo_days=20`, rate bounds `(0.01, 20.0)` | ✓ VERIFIED | 49 lines; frozen dataclass with `__post_init__` invariant validation. |
| `src/sbl_calc/cache.py` | Atomic JSON/Parquet I/O, key validation, `CacheCheckpointLedger` | ✓ VERIFIED | 177 lines; sibling `.tmp` + `_atomic_replace`, Windows path normalization, thread-safe ledger. |
| `src/sbl_calc/data/sbl_fetcher.py` | TWSE + TPEx SBL fetchers, `classify_asset_type`, `aggregate_sbl_daily`, `backfill_sbl_range` | ✓ VERIFIED | 553 lines; full TWSE/TPEx parsing, ROC conversion, resumable backfill. |
| `src/sbl_calc/data/market_fetcher.py` | Yahoo OHLCV (`.TW`/`.TWO`, 400d warm-up), FinMind + TWSE/TPEx margin fallback, `backfill_market_data` | ✓ VERIFIED | 948 lines; thread-safe per-path locks, fallback provenance, atomic Parquet persistence. |
| `src/sbl_calc/data/quality_gate.py` | `QualityGateResult`, `validate_sbl_records`, `build_taiwan_trading_calendar`, `align_to_trading_calendar`, `run_quality_gate` | ✓ VERIFIED | 406 lines; non-destructive outlier flagging, calendar alignment, 100% cache traceability report. |
| `src/sbl_calc/features/builder.py` | Stateless pure 5/20/60/120/240d `build_symbol_features`, `build_panel_features`, `list_feature_columns` | ✓ VERIFIED | 259 lines; strictly causal `<= t` SBL, price/vol, and margin features. |
| `src/sbl_calc/features/targets.py` | Multi-horizon 1/3/5/20d right-censored `attach_horizon_targets`, `list_target_columns` | ✓ VERIFIED | 132 lines; strict `(t+1..t+H)` slicing and D-05 `NaN` preservation. |
| `src/sbl_calc/features/leakage_audit.py` | `LeakageAuditResult`, `run_leakage_audit` | ✓ VERIFIED | 279 lines; perturbation invariance, stateless parity, target isolation, D-05 invariant checks. |
| `src/sbl_calc/splits/walk_forward.py` | `WalkForwardFold`, `generate_walk_forward_splits`, `save_walk_forward_splits`, `load_walk_forward_splits` | ✓ VERIFIED | 167 lines; expanding & rolling modes, hard `embargo_days >= max_horizon` guard. |
| `src/sbl_calc/pipeline.py` | `run_tracer_slice`, `compute_liquidity_eda_summary`, `run_full_pipeline`, `build_arg_parser`, `main` | ✓ VERIFIED | 956 lines; wires all layers with pre-write leakage gate and CLI flags. |
| `tests/test_tracer_e2e.py` | Single-symbol tracer e2e, causality, atomic cache, optional live smoke | ✓ VERIFIED | 408 lines; 3 passed, 1 skipped (opt-in live smoke). |
| `tests/test_ingestion_and_quality.py` | TWSE/TPEx SBL, resume, Yahoo hint, margin fallback, concurrency, quality gate | ✓ VERIFIED | 829 lines; 10 passed. |
| `tests/test_features_and_splits.py` | 5 windows, 4 horizons, parity, leakage audit, Walk-Forward splits, EDA, full pipeline & CLI | ✓ VERIFIED | 664 lines; 10 passed. |

### Key Link Verification

*Note: `gsd-tools query verify.key-links` reported `0` because its string matcher looked for raw `.py` file paths rather than Python module import paths (`from sbl_calc...`). Manual verification against source imports and call sites confirms all 10 key links are WIRED:*

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/data/sbl_fetcher.py` | `fetch_sbl_day_twse()`, `aggregate_sbl_daily()`, `backfill_sbl_range()` | ✓ WIRED | Imported at L41–L51; called in `run_tracer_slice` (L241, L258) and `run_full_pipeline` (L703). |
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/data/market_fetcher.py` | `fetch_yahoo_daily_bars()`, `fetch_finmind_stock_margin()`, `backfill_market_data()` | ✓ WIRED | Imported at L24–L39; called in `run_tracer_slice` (L223, L261, L269) and `run_full_pipeline` (L730). |
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/features/builder.py` | `build_symbol_features()`, `build_panel_features()`, `list_feature_columns()` | ✓ WIRED | Imported at L52–L57; called at L285, L747, L834. |
| `src/sbl_calc/data/sbl_fetcher.py` | `src/sbl_calc/cache.py` | `CacheCheckpointLedger`, `atomic_write_json`, `atomic_write_parquet` | ✓ WIRED | Imported at L19–L27; used at L333, L378, L470, L552. |
| `src/sbl_calc/data/market_fetcher.py` | `src/sbl_calc/cache.py` | `CacheCheckpointLedger`, `atomic_write_json`, `atomic_write_parquet` | ✓ WIRED | Imported at L21–L29; used at L109, L493, L606, L686, L774, L938–L942. |
| `src/sbl_calc/data/quality_gate.py` | `src/sbl_calc/data/sbl_fetcher.py` / `pipeline.py` | `run_quality_gate()` consumes SBL/OHLCV/margin frames and verifies `source_cache_path` | ✓ WIRED | Called by `run_full_pipeline` at L737; validates `source_cache_path` existence at L298–L316. |
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/features/targets.py` | `attach_horizon_targets()`, `list_target_columns()` | ✓ WIRED | `attach_horizon_targets` re-exported via `builder.py` (L11) and called at L289, L751; `list_target_columns` imported at L59, called at L835. |
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/features/leakage_audit.py` | `run_leakage_audit()` pre-write gate | ✓ WIRED | Imported at L58; called at L757 before Parquet writes at L810–L811, raising `RuntimeError` if `not audit_result.passed`. |
| `src/sbl_calc/pipeline.py` | `src/sbl_calc/splits/walk_forward.py` | `generate_walk_forward_splits()`, `save_walk_forward_splits()` | ✓ WIRED | Imported at L60–L64; called at L777, L788. |

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
|----------|---------------|--------|--------------------|--------|
| `src/sbl_calc/data/sbl_fetcher.py` | `payload` -> `daily_df` | Disk cache or TWSE `t13sa710` / TPEx `sblTrans` HTTP JSON | Yes (disk-first atomic cache + HTTP parser, zero hardcoded data) | ✓ FLOWING |
| `src/sbl_calc/data/market_fetcher.py` | `ohlcv_all`, `stock_margin_all`, `market_margin_df` | Disk cache or Yahoo v8 / FinMind / TWSE `MI_MARGN` / TPEx `margin/balance` | Yes (real parser + fallback provenance) | ✓ FLOWING |
| `src/sbl_calc/pipeline.py` | `feature_target_df`, `folds`, `liquidity_summary` | `qg_result.aligned_panel` -> `build_panel_features` -> `attach_horizon_targets` -> `run_leakage_audit` -> `generate_walk_forward_splits` | Yes (atomic Parquet/JSON outputs gated by quality & leakage checks) | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Full Phase 1 automated test suite | `.venv\Scripts\python.exe -m pytest tests/ -v` | `23 passed, 1 skipped in 6.76s` (0 warnings) | ✓ PASS |
| CLI entrypoint & documented flags | `.venv\Scripts\python.exe -m sbl_calc.pipeline --help` | Exit 0; exposes `--start-date`, `--end-date`, `--split-mode`, `--rolling-train-days`, `--embargo-days`, `--symbols`, `--offline-cache-only`, `--output-dir`, `--raw-cache-dir` | ✓ PASS |
| Live upstream API smoke test | `tests/test_tracer_e2e.py::test_tracer_slice_live_smoke` | Skipped in offline test run | ? SKIP (routed to Human Verification) |

### Probe Execution

No `scripts/*/tests/probe-*.sh` probes declared or present in Phase 01.

### Requirements Coverage

Cross-referenced all requirement IDs in `01-01-PLAN.md`, `01-02-PLAN.md`, and `01-03-PLAN.md` against `.planning/REQUIREMENTS.md` (Phase 1 maps `DATA-01`, `DATA-02`, `DATA-03`; 0 orphaned requirements):

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| `DATA-01` | 01-01, 01-02 | 建立台股全市場近 3 年證交所公開借券成交資料（費率、股數、日期等）擷取、清理與本地快取管線 | ✓ SATISFIED (offline) / ? NEEDS HUMAN (live API) | `sbl_fetcher.py`, `cache.py`, `quality_gate.py`, and passing offline tests; live endpoint schema check routed to human verification. |
| `DATA-02` | 01-01, 01-02 | 透過免費報價 API（復用 `投資決策平台` 接口模式）擷取對應個股之融資餘額、股價與波動率，並與借券成交資料完成嚴格時間對齊（無未來資訊洩漏） | ✓ SATISFIED (offline) / ? NEEDS HUMAN (live API) | `market_fetcher.py`, `quality_gate.py`, `leakage_audit.py`, and passing offline tests; live endpoint check routed to human verification. |
| `DATA-03` | 01-01, 01-03 | 建構 `5 / 20 / 60 / 120 / 240` 天多回看窗口特徵與 `1 / 3 / 5 / 20` 天未來目標標籤，並支援嚴格 Walk-Forward 時間切分 | ✓ SATISFIED | `builder.py`, `targets.py`, `leakage_audit.py`, `walk_forward.py`, `pipeline.py`, and 10 passing tests in `tests/test_features_and_splits.py`. |

### Anti-Patterns Found

Scanned all files in `src/sbl_calc/` for debt markers (`TBD`, `FIXME`, `XXX`), cleanup comments (`TODO`, `HACK`, `PLACEHOLDER`, `NotImplementedError`), and stub implementations:

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| None | — | 0 debt markers, 0 TODO/PLACEHOLDER, 0 stubs found | — | Clean architecture boundaries maintained (pure feature/target/split modules separated from HTTP/cache I/O). |

### Human Verification Required

### 1. Live External API Integration Smoke Test

**Test:** Run the opt-in live smoke test (`tests/test_tracer_e2e.py::test_tracer_slice_live_smoke`) or a short recent window of `.venv\Scripts\python.exe -m sbl_calc.pipeline --start-date <recent_start> --end-date <recent_end> --symbols 2330` without `--offline-cache-only`.
**Expected:** Live HTTP responses from TWSE (`t13sa710`), TPEx (`sblTrans`), Yahoo Finance v8 chart, and FinMind (or TWSE `MI_MARGN` / TPEx `margin/balance` fallback) parse cleanly, populate `data/raw/`, pass `run_quality_gate` (100% traceability) and `run_leakage_audit`, and materialize non-empty Parquet/JSON artifacts.
**Why human:** All 23 passing pytest cases execute offline against mocked/fixture payloads (`test_tracer_slice_live_smoke` was skipped). External service integration, live JSON field layout stability, and upstream per-IP throttling behavior require a live network check.

### Gaps Summary

No code gaps, missing artifacts, stubs, wiring defects, or anti-patterns were found. All 13 must-have truths and all 23 offline automated tests pass. Status is set to `human_needed` solely because live external service integration against TWSE, TPEx, Yahoo Finance, and FinMind endpoints has not yet been executed in a live network smoke test.

---

_Verified: 2026-12-05T07:19:20Z_
_Verifier: the agent (gsd-verifier)_
