---
phase: 01-data-pipeline
plan: 02
subsystem: data-pipeline
tags: [python, pandas, pyarrow, parquet, twse, tpex, yahoo-finance, finmind, sbl, quality-gate, concurrency]

requires:
  - phase: 01-data-pipeline
    provides: "Python 3.12 .venv, PipelineConfig, atomic cache layer, and 2330 tracer fetchers (01-01)"
provides:
  - "Full-market TWSE and TPEx SBL daily fetchers (fetch_sbl_day_twse, fetch_sbl_day_tpex), asset_type tagging (classify_asset_type), and 3-year resumable backfill (backfill_sbl_range)"
  - "Full-market Yahoo Finance OHLCV (.TW/.TWO market-hint suffixing, 400-day warm-up) and FinMind stock/market margin fetchers with TWSE/TPEx fallback (fetch_margin_with_fallback) and thread-safe backfill_market_data"
  - "Data Quality & Anti-Fake Gate (QualityGateResult, validate_sbl_records, build_taiwan_trading_calendar, align_to_trading_calendar, run_quality_gate) with non-destructive outlier flagging and data_quality_report.json"
affects: [01-data-pipeline, 02-modeling, 03-game-theory, 04-research-handoff, 05-live-inference]

actuals:
  tokens: 23428
  tasks: 3
  commits: 3

commits: 3
plan_head_before: c8ff1a7e768d7bade3003d1cabbd959d2b357c33
plan_head_after: 6c61ac94222c737cf50527e003d616874c346691

tech-stack:
  added: []
  patterns:
    - "Resumable (market, trade_date) SBL backfill tracked via CacheCheckpointLedger with ROC date conversion for TPEx"
    - "Market-hint Yahoo suffixing (.TW/.TWO) with 400-day warm-up window and FinMind -> TWSE/TPEx margin fallback with data_source provenance"
    - "Per-path threading locks + Windows-safe _atomic_replace retry and normalized safe_cache_path for concurrent cache writes"
    - "Non-destructive Data Quality & Anti-Fake Gate preserving raw rates with is_rate_outlier / is_rate_out_of_bounds flags and 100% raw cache traceability"

key-files:
  created:
    - src/sbl_calc/data/quality_gate.py
    - tests/test_ingestion_and_quality.py
  modified:
    - src/sbl_calc/data/sbl_fetcher.py
    - src/sbl_calc/data/market_fetcher.py
    - src/sbl_calc/cache.py

key-decisions:
  - "Use TPEx https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans with ROC YYY/MM/DD date conversion and shared canonical RAW_SBL_COLUMNS / DAILY_SBL_COLUMNS schema"
  - "Prefer market hint (TWSE -> .TW, TPEx -> .TWO) in fetch_yahoo_daily_bars before resolve_yahoo probing, and extend warm-up window by 400 calendar days"
  - "Fallback from FinMind margin API to TWSE MI_MARGN / TPEx balance endpoints on 429/5xx/empty with explicit data_source provenance"
  - "Harden cache.py safe_cache_path (strip Windows \\?\ prefix) and _atomic_replace (retry transient WinError 5) for concurrent multi-threaded backfill"
  - "Enforce non-destructive outlier flagging (is_rate_outlier, is_rate_out_of_bounds) and 100% raw cache file traceability in run_quality_gate"

patterns-established:
  - "Resumable Backfill Pattern: CacheCheckpointLedger tracks TWSE/TPEx date keys and per-symbol market keys to skip completed work on resume"
  - "Fallback & Provenance Pattern: margin records always carry data_source in {'finmind', 'twse_fallback', 'tpex_fallback'}"
  - "Quality Gate Contract: run_quality_gate validates bounds/shares/calendar/traceability and emits atomic data_quality_report.json"

requirements-completed: [DATA-01, DATA-02]

coverage:
  - id: D1
    description: "TWSE + TPEx full-market 3-year resumable SBL ingestion, asset_type classification, and daily distribution aggregation without synthetic zero-trade rows"
    requirement: "DATA-01"
    verification:
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_sbl_classify_asset_type"
        status: pass
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_sbl_parse_twse_and_tpex_payloads_canonical_schema"
        status: pass
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_sbl_aggregate_daily_distribution_and_no_synthetic_zero_days"
        status: pass
      - kind: integration
        ref: "tests/test_ingestion_and_quality.py::test_sbl_backfill_range_resumes_without_duplicate_network_calls"
        status: pass
    human_judgment: false
  - id: D2
    description: "Full-market Yahoo OHLCV (.TW/.TWO market hint, 400-day warm-up), FinMind margin with TWSE/TPEx fallback provenance, and thread-safe atomic cache/ledger concurrency"
    requirement: "DATA-02"
    verification:
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_market_yahoo_hint_avoids_404_probe_and_caches_atomically"
        status: pass
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_margin_fetch_with_fallback_and_provenance"
        status: pass
      - kind: integration
        ref: "tests/test_ingestion_and_quality.py::test_concurrent_backfill_market_data_atomic_cache_and_ledger"
        status: pass
    human_judgment: false
  - id: D3
    description: "Data Quality & Anti-Fake Gate validating rate bounds/shares/calendar, flagging extreme outliers non-destructively, and emitting data_quality_report.json with 100% raw cache traceability"
    requirement: "DATA-01"
    verification:
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_quality_gate_validate_sbl_records_flags_outliers_without_mutating"
        status: pass
      - kind: unit
        ref: "tests/test_ingestion_and_quality.py::test_quality_gate_trading_calendar_and_alignment"
        status: pass
      - kind: integration
        ref: "tests/test_ingestion_and_quality.py::test_quality_gate_run_traceability_and_report_json"
        status: pass
    human_judgment: false

duration: 22min
completed: 2026-12-05
status: complete
---

# Phase 01 Plan 02: Full-Market TWSE/TPEx Ingestion, Market Fallback, and Data Quality Gate Summary

**Resumable full-market TWSE + TPEx SBL ingestion, market-hint Yahoo OHLCV and FinMind/TWSE/TPEx fallback margin backfills with Windows-safe concurrent atomic caching, and a non-destructive Data Quality & Anti-Fake Gate emitting traceable JSON audit reports**

## Performance

- **Duration:** 22 min
- **Started:** 2026-12-05T03:58:03Z
- **Completed:** 2026-12-05T04:19:45Z
- **Tasks:** 3
- **Files modified:** 5

## Accomplishments
- Expanded `src/sbl_calc/data/sbl_fetcher.py` with `fetch_sbl_day_tpex`, `parse_tpex_sbl_payload`, `classify_asset_type`, ROC date conversion, `source_cache_path` propagation in `aggregate_sbl_daily`, and `backfill_sbl_range` using `CacheCheckpointLedger` for zero-duplicate resume across TWSE and TPEx.
- Expanded `src/sbl_calc/data/market_fetcher.py` with `market`-hint Yahoo Finance `.TW`/`.TWO` suffixing, 400-day warm-up date extension, `fetch_margin_with_fallback` (FinMind -> TWSE/TPEx with `data_source` provenance), and multi-threaded `backfill_market_data` protected by per-path locks and shared checkpoint ledger.
- Created `src/sbl_calc/data/quality_gate.py` (`QualityGateResult`, `validate_sbl_records`, `build_taiwan_trading_calendar`, `align_to_trading_calendar`, `run_quality_gate`) enforcing `[0.01%, 20.0%]` bounds, strictly positive shares, non-destructive `is_rate_outlier` / `is_rate_out_of_bounds` flagging, Taiwan trading calendar alignment without synthesizing zero-trade SBL rates, and 100% raw cache file traceability in `data_quality_report.json`.
- Verified all 10 new tests in `tests/test_ingestion_and_quality.py` and all 3 offline tracer tests in `tests/test_tracer_e2e.py` (`13 passed, 1 skipped`).

## Task Commits

Each task was committed atomically:

1. **Task 1: Expand TWSE + TPEx full-market 3-year SBL fetcher with resumable backfill** - `2769f63` (`feat(01-02)`)
2. **Task 2: Expand full-market Yahoo OHLCV and FinMind margin fetcher with TWSE/TPEx fallback and concurrency safety** - `f2e49b5` (`feat(01-02)`)
3. **Task 3: Implement Data Quality & Anti-Fake Gate and traceability audit report** - `6c61ac9` (`feat(01-02)`)

## Files Created/Modified
- `src/sbl_calc/data/sbl_fetcher.py` - Added TPEx SBL fetcher/parser, `classify_asset_type`, `to_roc_date`, `source_cache_path` retention in `aggregate_sbl_daily`, and resumable `backfill_sbl_range`
- `src/sbl_calc/data/market_fetcher.py` - Added `market` hint in `fetch_yahoo_daily_bars`/`resolve_yahoo`, 400-day warm-up window, `fetch_margin_with_fallback` (TWSE/TPEx fallback + `data_source`), and concurrent `backfill_market_data`
- `src/sbl_calc/cache.py` - Normalized Windows `\\?\` extended-length paths in `safe_cache_path` and added `_atomic_replace` retry for transient `PermissionError` under concurrent writes
- `src/sbl_calc/data/quality_gate.py` - Implemented `QualityGateResult`, `validate_sbl_records`, `build_taiwan_trading_calendar`, `align_to_trading_calendar`, and `run_quality_gate`
- `tests/test_ingestion_and_quality.py` - Added 10 unit and integration tests covering TWSE/TPEx parsing, resume without duplicate calls, Yahoo hints, margin fallback provenance, concurrent backfill safety, and quality gate enforcement

## Decisions Made
- Used TPEx `https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans` with ROC `YYY/MM/DD` dates and unified both TWSE and TPEx payloads onto the identical `RAW_SBL_COLUMNS` / `DAILY_SBL_COLUMNS` schema.
- Added a 400-calendar-day warm-up extension (`WARMUP_CALENDAR_DAYS = 400`) for OHLCV and margin fetches so 240-trading-day rolling features have full history from `start_date`.
- Attached explicit `data_source` provenance (`finmind`, `twse_fallback`, `tpex_fallback`) on stock and market margin records.
- Enforced non-destructive outlier flagging (`is_rate_outlier`, `is_rate_out_of_bounds`) and excluded untraceable or non-trading-day SBL rows with explicit counts in `data_quality_report.json`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Stripped Windows extended-length `\\?\` prefix in `safe_cache_path`**
- **Found during:** Task 2 (`test_concurrent_backfill_market_data_atomic_cache_and_ledger`)
- **Issue:** On Windows, `Path.resolve()` returned a `\\?\C:\...` path for deeper cache files while `base_dir.resolve()` returned `C:\...`, triggering a false `ValueError: Cache path escapes base directory`.
- **Fix:** Added `_normalize_resolved_path` in `src/sbl_calc/cache.py` to strip `\\?\` / `\\?\UNC\` prefixes before parent containment validation.
- **Files modified:** `src/sbl_calc/cache.py`
- **Verification:** Re-ran `pytest tests/test_ingestion_and_quality.py -k "market or margin or concurrent" -v`.
- **Committed in:** `f2e49b5` (Task 2 commit)

**2. [Rule 1 - Bug] Added bounded retry to `_atomic_replace` for Windows concurrent `os.replace` contention**
- **Found during:** Task 2 (`test_concurrent_backfill_market_data_atomic_cache_and_ledger`)
- **Issue:** Concurrent multi-threaded updates to `checkpoint_ledger.json` transiently hit `PermissionError: [WinError 5]` during `os.replace` on Windows.
- **Fix:** Added `_atomic_replace(src, dst, retries=10)` with short backoff in `src/sbl_calc/cache.py` for `atomic_write_json` and `atomic_write_parquet`.
- **Files modified:** `src/sbl_calc/cache.py`
- **Verification:** `test_concurrent_backfill_market_data_atomic_cache_and_ledger` passed with 3 concurrent `backfill_market_data` pools x 4 workers each and zero corrupted JSON/Parquet files.
- **Committed in:** `f2e49b5` (Task 2 commit)

---

**Total deviations:** 2 auto-fixed (2 bugs)
**Impact on plan:** Both fixes directly hardened Windows concurrency safety required by DATA-02 / T-01-06; no scope creep.

## Issues Encountered
None beyond the two Windows filesystem concurrency issues documented and fixed above.

## Known Stubs
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Full-market TWSE + TPEx SBL ingestion, Yahoo OHLCV + FinMind/exchange-fallback margin backfills, and the Data Quality & Anti-Fake Gate are implemented and verified.
- Ready for Plan 01-03 (full multi-window feature engineering, multi-horizon targets, Walk-Forward embargoed splits, and batch pipeline CLI).

## Self-Check: PASSED
- All 5 deliverable files plus `.planning/phases/01-data-pipeline/01-02-SUMMARY.md` verified present on disk.
- Task commits `2769f63`, `f2e49b5`, and `6c61ac9` verified reachable as ancestors of `HEAD` and matched by `gsd-tools check evaluation-scope --plan 01-02 --commits-only --raw`.
- All acceptance criteria and tests verified green (`13 passed, 1 skipped`).

---
*Phase: 01-data-pipeline*
*Completed: 2026-12-05*
