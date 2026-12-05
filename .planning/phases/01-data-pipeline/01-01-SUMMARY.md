---
phase: 01-data-pipeline
plan: 01
subsystem: data-pipeline
tags: [python, pandas, pyarrow, parquet, twse, yahoo-finance, finmind, sbl, zero-leakage]

requires: []
provides:
  - "Python 3.12 .venv and sbl_calc package with immutable PipelineConfig and atomic JSON/Parquet cache + CacheCheckpointLedger"
  - "TWSE public SBL daily transaction fetcher (fetch_sbl_day_twse) and daily rate distribution aggregator (aggregate_sbl_daily)"
  - "Yahoo Finance daily OHLCV (fetch_yahoo_daily_bars) and FinMind stock/market margin fetchers with disk-first atomic cache"
  - "Pure zero-leakage <= t feature builder (build_symbol_features) and NaN-preserving multi-horizon target builder (attach_horizon_targets)"
  - "End-to-end 2330 tracer pipeline (run_tracer_slice) with 20-day embargoed chronological split and offline e2e test suite"
affects: [01-data-pipeline, 02-modeling, 03-game-theory, 04-research-handoff, 05-live-inference]

actuals:
  tokens: 18942
  tasks: 3
  commits: 2

commits: 2
plan_head_before: 9a38705d0557b10bc4d983ce3c3f621d5045a346
plan_head_after: d112c46cb715eef06d5aaa04484af716a80a39a5

tech-stack:
  added: [pandas, pyarrow, numpy, pytest, hatchling]
  patterns:
    - "Atomic temp-file + os.replace disk caching with regex-validated symbol/date keys (T-01-01)"
    - "Disk-first fetch with stdlib urllib.request, retry/backoff, and timeout=15s (T-01-02)"
    - "Pure causal <= t feature builder shared between batch research and live inference (D-07, T-01-03)"
    - "NaN-preserving zero-fill horizon rate targets paired with binary target_has_fill_H (D-04, D-05)"
    - "Chronological 1-fold split enforcing (val_start_idx - train_end_idx) > 20 trading days (D-09)"

key-files:
  created:
    - pyproject.toml
    - .gitignore
    - src/sbl_calc/__init__.py
    - src/sbl_calc/config.py
    - src/sbl_calc/cache.py
    - src/sbl_calc/data/sbl_fetcher.py
    - src/sbl_calc/data/market_fetcher.py
    - src/sbl_calc/features/builder.py
    - src/sbl_calc/pipeline.py
    - tests/test_tracer_e2e.py
  modified: []

key-decisions:
  - "Use TWSE rwd/zh/lending/t13sa710 endpoint via stdlib urllib.request with retry/backoff and atomic disk cache"
  - "Preserve raw SBL rate outliers outside [0.01%, 20.0%] with explicit rate_outlier_flag and has_rate_outlier audit columns (D-03)"
  - "Leave target_max_rate_H and target_vwap_rate_H as NaN when target_has_fill_H == 0 instead of 0% or carry-forward fill (D-05)"
  - "Set pytest addopts --basetemp=.pytest_cache/tmp in pyproject.toml to avoid Windows system Temp symlink PermissionError"

patterns-established:
  - "Atomic Cache Pattern: all raw JSON, Parquet outputs, and checkpoint ledger writes use sibling .tmp + os.replace"
  - "Zero-Leakage Contract: build_symbol_features strips target_* columns and computes only <= t rolling/ffill features"
  - "Embargoed Split Invariant: chronological splits enforce gap >= 20 trading days matching max(HORIZONS)"

requirements-completed: [DATA-01, DATA-02, DATA-03]

coverage:
  - id: D1
    description: "Python 3.12 .venv with human-verified PyPI dependencies (pandas, pyarrow, pytest), PipelineConfig, and atomic JSON/Parquet cache layer + CacheCheckpointLedger"
    requirement: "DATA-02"
    verification:
      - kind: unit
        ref: "tests/test_tracer_e2e.py::test_atomic_cache_and_key_validation"
        status: pass
    human_judgment: false
  - id: D2
    description: "End-to-end 2330 tracer slice wiring TWSE SBL fetcher/aggregator, Yahoo OHLCV, and FinMind margin fetchers into aligned Parquet and JSON summary artifacts"
    requirement: "DATA-01"
    verification:
      - kind: e2e
        ref: "tests/test_tracer_e2e.py::test_tracer_slice_e2e_offline"
        status: pass
    human_judgment: false
  - id: D3
    description: "Zero-leakage <= t feature engineering, NaN-preserving zero-fill horizon targets, and >20-day embargoed chronological split"
    requirement: "DATA-03"
    verification:
      - kind: integration
        ref: "tests/test_tracer_e2e.py::test_zero_leakage_causality"
        status: pass
      - kind: e2e
        ref: "tests/test_tracer_e2e.py::test_tracer_slice_e2e_offline"
        status: pass
    human_judgment: false

duration: 15min
completed: 2026-12-05
status: complete
---

# Phase 01 Plan 01: Environment, Atomic Cache, and 2330 End-to-End Tracer Slice Summary

**Python 3.12 `sbl_calc` package with atomic JSON/Parquet disk caching, TWSE SBL + Yahoo OHLCV + FinMind margin fetchers, causal `<= t` feature/target builders, and a verified 2330 end-to-end tracer pipeline with a 20-day embargoed split**

## Performance

- **Duration:** 15 min (resumed at Task 3 after prior executor HTTP 502)
- **Started:** 2026-12-05T03:30:55Z
- **Completed:** 2026-12-05T03:45:44Z
- **Tasks:** 3
- **Files modified:** 10

## Accomplishments
- Obtained explicit human verification for PyPI packages (`pandas`, `pyarrow`, `pytest`), initialized Python 3.12 `.venv`, `pyproject.toml`, `.gitignore`, immutable `PipelineConfig`, and atomic `cache.py` (`atomic_write_json`, `read_json`, `atomic_write_parquet`, `CacheCheckpointLedger`) with path-traversal rejection.
- Implemented and wired the full single-symbol `2330` tracer slice (`src/sbl_calc/data/sbl_fetcher.py`, `src/sbl_calc/data/market_fetcher.py`, `src/sbl_calc/features/builder.py`, `src/sbl_calc/pipeline.py`) covering TWSE SBL fetching/aggregation, Yahoo Finance OHLCV + FinMind margin caching, strict `<= t` alignment/features, NaN-preserving horizon targets, 20-day embargoed split, and atomic Parquet/JSON output.
- Verified the tracer end-to-end via `tests/test_tracer_e2e.py` (3 passed, 1 optional live-smoke skipped), confirming exact daily rate aggregation, raw outlier preservation with flags, zero-leakage causality under future perturbation, NaN preservation on zero-fill horizons, and `(val_start_idx - train_end_idx) > 20`.
- Passed the auto-mode tracer feedback gate (`Tracer verified end-to-end`) on post-commit re-run of `.venv\Scripts\python.exe -m pytest tests/test_tracer_e2e.py -v`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Verify PyPI package legitimacy before .venv installation** - `—` (blocking human-verify checkpoint; user approved `pandas`, `pyarrow`, `pytest`)
2. **Task 2: Initialize .venv, pyproject.toml, PipelineConfig, and atomic cache layer** - `1eb9a38` (`chore(01-01)`)
3. **Task 3: End-to-end single-symbol tracer slice (2330 fetch -> cache -> align -> features/targets -> embargoed split)** - `d112c46` (`feat(01-01)`)

## Files Created/Modified
- `pyproject.toml` - Python >=3.12 `sbl-calc` project config, dependencies, and pytest options (`--basetemp=.pytest_cache/tmp`)
- `.gitignore` - Excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, `data/processed/`, and `*.parquet`
- `src/sbl_calc/__init__.py` - Package exports
- `src/sbl_calc/config.py` - Immutable `PipelineConfig` dataclass (`LOOKBACK_WINDOWS`, `HORIZONS`, `EMBARGO_DAYS=20`, rate bounds)
- `src/sbl_calc/cache.py` - Atomic `.tmp` + `os.replace` JSON/Parquet I/O, key validation, and `CacheCheckpointLedger`
- `src/sbl_calc/data/sbl_fetcher.py` - TWSE `t13sa710` SBL fetcher with retry/backoff, disk-first cache, outlier flagging, and `aggregate_sbl_daily`
- `src/sbl_calc/data/market_fetcher.py` - Ported Yahoo Finance OHLCV and FinMind stock/market margin fetchers with atomic disk caching
- `src/sbl_calc/features/builder.py` - Pure `<= t` `build_symbol_features` and NaN-preserving `attach_horizon_targets`
- `src/sbl_calc/pipeline.py` - `run_tracer_slice` and `compute_embargoed_split` wiring all layers to Parquet + JSON summary
- `tests/test_tracer_e2e.py` - Deterministic offline e2e, zero-leakage causality, atomic cache validation, and optional live-smoke tests

## Decisions Made
- Used TWSE `https://www.twse.com.tw/rwd/zh/lending/t13sa710` with stdlib `urllib.request`, `timeout=15.0`, exponential backoff on 429/5xx, and atomic raw JSON caching.
- Preserved raw rate values outside `[0.01%, 20.0%]` alongside boolean `rate_outlier_flag` / `has_rate_outlier` columns per D-03.
- Kept `target_max_rate_H` and `target_vwap_rate_H` as `NaN` whenever `target_has_fill_H == 0` across all horizons `(1, 3, 5, 20)` per D-04/D-05.
- Configured pytest `addopts = ["--basetemp=.pytest_cache/tmp"]` in `pyproject.toml` so test runs stay isolated inside the repo's ignored `.pytest_cache/` directory on Windows.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Configured local pytest `--basetemp` to bypass Windows Temp symlink PermissionError**
- **Found during:** Task 3 (running `pytest tests/test_tracer_e2e.py -v`)
- **Issue:** All 3 offline tests passed, but pytest session teardown crashed with `PermissionError: [WinError 5]` in `_pytest.pathlib.cleanup_dead_symlinks` on `C:\Users\ricky\AppData\Local\Temp\pytest-of-ricky\pytest-current`.
- **Fix:** Added `addopts = ["--basetemp=.pytest_cache/tmp"]` under `[tool.pytest.ini_options]` in `pyproject.toml`.
- **Files modified:** `pyproject.toml`
- **Verification:** `.venv\Scripts\python.exe -m pytest tests/test_tracer_e2e.py -v` exited 0 with `3 passed, 1 skipped`.
- **Committed in:** `d112c46` (part of Task 3 commit)

---

**Total deviations:** 1 auto-fixed (1 blocking)
**Impact on plan:** Necessary for deterministic pytest execution on Windows; no scope creep.

## Issues Encountered
- Prior executor terminated with HTTP 502 after committing Task 2 (`1eb9a38`) and writing partial untracked Task 3 source files; continuation executor audited all existing Task 3 modules against `01-01-PLAN.md`, implemented `tests/test_tracer_e2e.py`, resolved the Windows pytest temp cleanup error, and completed verification and commits.

## Known Stubs
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- The single-symbol `2330` tracer slice is verified end-to-end with zero-leakage causality and atomic Parquet/JSON persistence.
- Ready for Plan 01-02 (full-market TWSE + TPEx 3-year ingestion, data quality audit report, and resumable batch runner).

## Self-Check: PASSED
- All 10 deliverable files plus `.planning/phases/01-data-pipeline/01-01-SUMMARY.md` verified present on disk.
- Task commits `1eb9a38` and `d112c46` verified reachable as ancestors of `HEAD` and matched by `gsd-tools check evaluation-scope --plan 01-01 --commits-only`.
- All Task 3 acceptance criteria and auto-mode tracer feedback gate verified green (`3 passed, 1 skipped`).

---
*Phase: 01-data-pipeline*
*Completed: 2026-12-05*
