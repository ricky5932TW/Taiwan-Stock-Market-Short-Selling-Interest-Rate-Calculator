---
phase: 01-data-pipeline
plan: 03
subsystem: data-pipeline
tags: [python, pandas, numpy, pyarrow, parquet, feature-engineering, targets, leakage-audit, walk-forward, cli]

requires:
  - phase: 01-data-pipeline
    provides: "Full-market TWSE/TPEx SBL ingestion, Yahoo OHLCV + FinMind/exchange-fallback margin backfills, and Data Quality & Anti-Fake Gate (01-02)"
provides:
  - "Shared pure 5/20/60/120/240-day multi-window SBL, price/volatility, and margin feature builder (build_symbol_features, build_panel_features, list_feature_columns) with zero training-serving skew"
  - "Multi-horizon (1/3/5/20-day) right-censored target generator (attach_horizon_targets, list_target_columns) preserving NaN rate targets on zero-fill horizons"
  - "Automated Zero-Leakage Auditor (LeakageAuditResult, run_leakage_audit) verifying future-perturbation invariance, stateless feature parity, and D-05 NaN target invariants"
  - "Deterministic Expanding/Rolling Walk-Forward splitter (WalkForwardFold, generate_walk_forward_splits, save_walk_forward_splits, load_walk_forward_splits) enforcing embargo_days >= 20"
  - "Full-market Phase 1 CLI pipeline (compute_liquidity_eda_summary, run_full_pipeline, build_arg_parser, main) emitting atomic Parquet datasets and JSON audit/EDA/schema/split artifacts"
affects: [01-data-pipeline, 02-modeling, 03-game-theory, 04-research-handoff, 05-live-inference]

actuals:
  tokens: 23733
  tasks: 3
  commits: 3

commits: 3
plan_head_before: bfac383dd4c4f516244c704927ec755cb6e5f661
plan_head_after: 9994853b9c7be178ee50d9c1069368a36927ae76

tech-stack:
  added: []
  patterns:
    - "Stateless pure single-symbol feature builder shared identically by batch panel research and Phase 5 live inference"
    - "Right-censored multi-horizon target labeling preserving NaN rate targets whenever target_has_fill_H == 0"
    - "Automated future-perturbation invariance and global-scaling leakage gate blocking Parquet materialization on failure"
    - "Deterministic Expanding/Rolling Walk-Forward splitter with mandatory >= 20 trading-day purge/embargo gap persisted as JSON"
    - "Data-driven 60-day SBL liquidity stratification (active/moderate/illiquid) calibrated empirically via p25/p75 quantiles"

key-files:
  created:
    - src/sbl_calc/features/targets.py
    - src/sbl_calc/features/leakage_audit.py
    - src/sbl_calc/splits/__init__.py
    - src/sbl_calc/splits/walk_forward.py
    - tests/test_features_and_splits.py
  modified:
    - src/sbl_calc/features/builder.py
    - src/sbl_calc/pipeline.py

key-decisions:
  - "Keep build_symbol_features strictly stateless and per-symbol (no cross-symbol or full-dataset scaling/imputation) and have build_panel_features delegate per symbol to guarantee bit-identical training-serving parity"
  - "Enforce D-05 right-censored targets in attach_horizon_targets: zero-fill windows set target_has_fill_H=0, target_total_shares_H=0, and keep target_max_rate_H/target_vwap_rate_H as NaN; incomplete trailing horizons set all four targets to NaN"
  - "Gate run_full_pipeline on run_leakage_audit before writing features_targets.parquet, aborting with RuntimeError and non-zero CLI exit if any future-perturbation, global-scaling, target-overlap, or zero-fill rate violation occurs"
  - "Enforce embargo_days >= max_horizon (default 20 trading days) in generate_walk_forward_splits across both expanding and rolling modes and persist fold boundaries atomically to walk_forward_splits.json"
  - "Calibrate 60-day SBL liquidity tiers (active/moderate/illiquid) empirically from p25/p75 quantiles across market and asset_type in liquidity_eda_summary.json rather than hardcoding arbitrary thresholds"

patterns-established:
  - "Training-Serving Parity Contract: batch build_panel_features delegates strictly to single-symbol build_symbol_features"
  - "Pre-Write Leakage Gate: run_leakage_audit executes before atomic Parquet output and writes leakage_audit_report.json regardless of pass/fail"
  - "Persistent Embargoed Split Contract: walk_forward_splits.json defines shared Expanding/Rolling fold boundaries for Phases 2-4"

requirements-completed: [DATA-03]

coverage:
  - id: D1
    description: "Shared pure 5/20/60/120/240-day SBL, price/volatility, and margin feature builder with batch-vs-online parity and 1/3/5/20-day right-censored targets"
    requirement: "DATA-03"
    verification:
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_feature_builder_all_five_windows_and_values"
        status: pass
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_batch_vs_single_symbol_feature_parity"
        status: pass
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_attach_horizon_targets_multi_horizon_and_nan_preservation"
        status: pass
    human_judgment: false
  - id: D2
    description: "Automated Zero-Leakage Auditor (perturbation invariance, stateless parity, D-05 zero-fill target invariant) and deterministic Expanding/Rolling Walk-Forward splitter with embargo_days >= 20"
    requirement: "DATA-03"
    verification:
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_leakage_audit_passes_clean_and_catches_lookahead"
        status: pass
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_leakage_audit_catches_zero_fill_target_violation_and_global_scaling"
        status: pass
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_walk_forward_splits_expanding_rolling_and_embargo_enforcement"
        status: pass
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_walk_forward_splits_save_and_load_roundtrip"
        status: pass
    human_judgment: false
  - id: D3
    description: "Full-market Phase 1 CLI pipeline, empirical 60-day liquidity-tier EDA summary, leakage-abort gate, and atomic Parquet/JSON materialization"
    requirement: "DATA-03"
    verification:
      - kind: unit
        ref: "tests/test_features_and_splits.py::test_compute_liquidity_eda_summary_empirical_tiers"
        status: pass
      - kind: integration
        ref: "tests/test_features_and_splits.py::test_run_full_pipeline_offline_end_to_end_and_leakage_abort"
        status: pass
      - kind: integration
        ref: "tests/test_features_and_splits.py::test_pipeline_cli_help_and_arg_parser"
        status: pass
    human_judgment: false

duration: 14min
completed: 2026-12-05
status: complete
---

# Phase 01 Plan 03: Multi-Window Features, Multi-Horizon Targets, Zero-Leakage Audit, Walk-Forward Splits, and Full-Market CLI Pipeline Summary

**Stateless 5/20/60/120/240-day SBL/volatility/margin feature engineering with bit-identical batch-vs-online parity, right-censored 1/3/5/20-day targets, an automated future-perturbation zero-leakage gate, embargoed Expanding/Rolling Walk-Forward splits, and a full-market CLI pipeline emitting atomic Parquet and JSON artifacts**

## Performance

- **Duration:** 14 min (resumed from Task 3 after prior executor HTTP 429)
- **Started:** 2026-12-05T06:42:08Z
- **Completed:** 2026-12-05T06:55:42Z
- **Tasks:** 3
- **Files modified:** 7

## Accomplishments
- Expanded `src/sbl_calc/features/builder.py` (`build_symbol_features`, `build_panel_features`, `list_feature_columns`) to compute strictly causal (`<= t`) SBL, price/volatility (annualized realized volatility, Parkinson volatility, ATR%, log returns, log volume), and margin features across all 5 lookback windows `(5, 20, 60, 120, 240)` with verified bit-identical parity between batch research and Phase 5 single-symbol online inference.
- Created `src/sbl_calc/features/targets.py` (`attach_horizon_targets`, `list_target_columns`) computing strictly future `(t+1..t+H)` targets (`target_max_rate_H`, `target_vwap_rate_H`, `target_has_fill_H`, `target_total_shares_H`) for `H in (1, 3, 5, 20)`, enforcing D-05 `NaN` preservation on zero-fill horizons and incomplete trailing rows.
- Created `src/sbl_calc/features/leakage_audit.py` (`LeakageAuditResult`, `run_leakage_audit`) verifying future-perturbation invariance across deterministic cutoffs, stateless single-symbol parity (catching pre-split global scaling/imputation), target-column isolation, and zero-fill NaN target invariants.
- Created `src/sbl_calc/splits/walk_forward.py` (`WalkForwardFold`, `generate_walk_forward_splits`, `save_walk_forward_splits`, `load_walk_forward_splits`) supporting `expanding` and `rolling` modes with mandatory `embargo_days >= max_horizon` (default 20 trading days) and atomic JSON persistence.
- Completed `src/sbl_calc/pipeline.py` (`compute_liquidity_eda_summary`, `run_full_pipeline`, `build_arg_parser`, `main`) chaining ingestion/offline cache load, Data Quality Gate, feature/target generation, mandatory zero-leakage gate (aborting before writing final Parquet on failure), Walk-Forward split persistence, empirical 60-day liquidity-tier EDA calibration, and atomic Parquet/JSON outputs.
- Verified the entire Phase 1 test suite (`tests/test_features_and_splits.py`, `tests/test_ingestion_and_quality.py`, `tests/test_tracer_e2e.py`) passes cleanly (`23 passed, 1 skipped`) and `.venv\Scripts\python.exe -m sbl_calc.pipeline --help` exits 0 with all documented flags.

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement full 5/20/60/120/240d pure feature builder and 1/3/5/20d right-censored target generator** - `03670bc` (`feat(01-03)`)
2. **Task 2: Implement automated Zero-Leakage Auditor and embargoed Walk-Forward splitter** - `70d497e` (`feat(01-03)`)
3. **Task 3: Wire full-market Phase 1 CLI pipeline, liquidity-tier EDA summary, and final Parquet/JSON outputs** - `9994853` (`feat(01-03)`)

## Files Created/Modified
- `src/sbl_calc/features/builder.py` - Full 5/20/60/120/240-day pure causal feature builder (`build_symbol_features`, `build_panel_features`, `list_feature_columns`)
- `src/sbl_calc/features/targets.py` - Multi-horizon (1/3/5/20-day) right-censored target generator (`attach_horizon_targets`, `list_target_columns`)
- `src/sbl_calc/features/leakage_audit.py` - Automated Zero-Leakage Auditor (`LeakageAuditResult`, `run_leakage_audit`)
- `src/sbl_calc/splits/__init__.py` - Splits package exports
- `src/sbl_calc/splits/walk_forward.py` - Deterministic Expanding/Rolling Walk-Forward splitter with `embargo_days >= 20` and atomic JSON save/load
- `src/sbl_calc/pipeline.py` - Full-market Phase 1 CLI orchestrator (`compute_liquidity_eda_summary`, `run_full_pipeline`, `build_arg_parser`, `main`) preserving single-symbol tracer entrypoint
- `tests/test_features_and_splits.py` - 10 unit and integration tests covering all 5 lookback windows, 4 horizons, training-serving parity, leakage perturbation/global-scaling/D-05 checks, embargoed splits, liquidity EDA, offline end-to-end pipeline, leakage abort, and CLI flags

## Decisions Made
- Kept `build_symbol_features` strictly stateless and delegated `build_panel_features` per symbol so Phase 5 single-symbol online inference shares the exact code path without training-serving skew.
- Preserved `run_tracer_slice` alongside `run_full_pipeline` in `src/sbl_calc/pipeline.py` so existing tracer tests remain intact.
- Enforced `run_leakage_audit` as a mandatory pre-write gate in `run_full_pipeline`: `leakage_audit_report.json` is always written for diagnostics, while `features_targets.parquet` is withheld and `RuntimeError` (non-zero CLI exit) is raised on failure.
- Calibrated 60-day SBL liquidity tiers (`active`, `moderate`, `illiquid`) empirically via `p25`/`p75` quantiles across `market` (`TWSE`/`TPEx`) and `asset_type` (`stock`/`ETF`) in `liquidity_eda_summary.json`.

## Deviations from Plan
None - plan executed exactly as written.

## Issues Encountered
Prior executor stopped after committing Tasks 1 (`03670bc`) and 2 (`70d497e`) due to an HTTP 429 quota error. Resumed cleanly from Task 3 without redoing Tasks 1–2; no implementation bugs encountered.

## Known Stubs
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Phase 1 (`01-data-pipeline`) is complete across all 3 plans (`01-01`, `01-02`, `01-03`) covering `DATA-01`, `DATA-02`, and `DATA-03`.
- Cleaned Parquet feature/target contracts, zero-leakage verification gate, empirical liquidity-tier EDA summary, and deterministic embargoed Walk-Forward splits are ready for Phase 2 (multi-horizon scikit-learn modeling and quantile calibration).

## Self-Check: PASSED
- All 7 deliverable files (`src/sbl_calc/features/builder.py`, `src/sbl_calc/features/targets.py`, `src/sbl_calc/features/leakage_audit.py`, `src/sbl_calc/splits/__init__.py`, `src/sbl_calc/splits/walk_forward.py`, `src/sbl_calc/pipeline.py`, `tests/test_features_and_splits.py`) verified present on disk.
- Task commits `03670bc`, `70d497e`, and `9994853` verified reachable as ancestors of `HEAD` and matched by `gsd-tools check evaluation-scope --plan 01-03 --commits-only --raw`.
- All acceptance criteria and Phase 1 tests verified green (`23 passed, 1 skipped` in `tests/` and `python -m sbl_calc.pipeline --help` exit 0).

---
*Phase: 01-data-pipeline*
*Completed: 2026-12-05*
