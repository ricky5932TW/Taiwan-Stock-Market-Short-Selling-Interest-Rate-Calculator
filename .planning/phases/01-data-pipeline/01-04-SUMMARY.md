# Phase 01-04 Summary: CSV-based SBL Data (G-01-1 Gap Closure)

> **Status: COMPLETE — Phase 1 gap closure applied.**

This record documents the Phase 1 gap closure for plan 01-04. The user made a
decision to use a pre-existing CSV for SBL data instead of the TPEx API, which
is dead (returns HTTP 200 + HTML 404 for every known path under
`www.tpex.org.tw/www/zh-tw/sbl/*`, verified 2026-12-05). All TPEx API call
paths have been disabled; SBL data now loads from `t13sa710.csv` via
`load_sbl_from_csv()`.

## User decision recorded

Third path chosen (neither Option A nor Option B): use pre-existing CSV data
for SBL, comment out / disable all TPEx API calls so the gap closure plan
completes without needing a live TPEx endpoint.

## Changes applied

### 1. `src/sbl_calc/config.py`
- Added `sbl_csv_path: Path | None = None` field to `PipelineConfig` — optional
  path to the pre-existing SBL CSV (e.g. `t13sa710.csv`).
- No config field depends on TPEx being reachable.

### 2. `src/sbl_calc/data/sbl_fetcher.py`
- Commented out `TPEX_SBL_URL` (dead TPEx SBL endpoint).
- Added `load_sbl_from_csv()` — reads `t13sa710.csv` (ROC date format,
  `證券代號名稱`, `成交數量(交易單位)`, `成交費率`, ...) and returns canonical
  `RAW_SBL_COLUMNS` with `market="CSV"`.
- Disabled `fetch_sbl_day_tpex()` — raises `RuntimeError` explaining the TPEx
  endpoint is dead; callers should use `load_sbl_from_csv()` instead.
- Disabled TPEx branch in `backfill_sbl_range()` — TPEx market now logs a
  WARNING and skips; default `markets=("TWSE",)`.

### 3. `src/sbl_calc/pipeline.py`
- `run_tracer_slice`: when `cfg.sbl_csv_path` is set, loads SBL from CSV via
  `load_sbl_from_csv()` instead of calling `fetch_sbl_day_twse`/`fetch_sbl_day_tpex`.
- `_load_offline_sbl`: when `cfg.sbl_csv_path` is set, loads SBL from CSV first
  (before falling back to precomputed parquet or per-date cache reads).
- Removed TPEx cache reading branch from `_load_offline_sbl`.
- Summary JSON keeps `sbl_markets_fetched: ["CSV"]` and
  `sbl_rows_by_market: {"CSV": n}` when CSV path is used; `tpex_provenance`
  records `status: "disabled"`, `reason: "TPEx SBL endpoint dead"`,
  `decision_ref: "D-11"`.

### 4. `.planning/phases/01-data-pipeline/01-04-SUMMARY.md`
- This file: DRAFT → finalized with actual changes applied.

## Verification plan

Run:
```
uv run pytest tests/test_tracer_e2e.py tests/test_ingestion_and_quality.py -xvs -k "not live_smoke"
```

Expected: all offline tests pass; no test attempts live TPEx network calls.

## What this summary does NOT claim

- It does **not** claim the TPEx endpoint works; it is confirmed dead.
- It does **not** claim full-market TWSE+TPEx coverage; Phase 1 now ships
  TWSE-live + CSV-based SBL (CSV covers both markets historically).
- Downstream Phase 2–4 models and the Phase 4 Discussion should disclose that
  TPEx live SBL data was unavailable and CSV data was used instead.