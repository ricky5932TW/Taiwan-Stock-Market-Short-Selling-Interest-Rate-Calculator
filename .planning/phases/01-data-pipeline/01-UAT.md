---
status: complete
phase: 01-data-pipeline
source: [01-VERIFICATION.md]
started: 2026-12-05T07:24:15Z
updated: 2026-12-05T08:23:28.515Z
---

## Current Test

[testing complete]

## Tests

### 1. Run live upstream smoke test against TWSE, TPEx, Yahoo Finance, and FinMind endpoints (e.g., opt-in tests/test_tracer_e2e.py::test_tracer_slice_live_smoke and a short-window python -m sbl_calc.pipeline run without --offline-cache-only).
expected: Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors.
result: issue
reported: "Live smoke test failed on two upstream SBL endpoints: (1) test_tracer_slice_live_smoke failed twice consecutively at 2025-03-18 (after 45 cached days) with HTTP 307 Temporary Redirect from TWSE t13sa710 (not retried by _http_get_json_with_retry); (2) fetch_sbl_day_tpex('2025-03-18') failed with JSONDecodeError (Expecting value: line 1 column 1 (char 0)) from https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans?l=zh-tw&d=114/03/18&o=json. Yahoo OHLCV, FinMind stock/market margin, and single-day TWSE SBL passed."
severity: blocker

## Summary

total: 1
passed: 0
issues: 1
pending: 0
skipped: 0
blocked: 0

## Gaps

- gap_id: G-01-1
  truth: "Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors."
  status: failed
  reason: "Live smoke test failed: (1) TWSE t13sa710 returned HTTP 307 Temporary Redirect after 45 consecutive daily requests in test_tracer_slice_live_smoke; (2) TPEx sblTrans returned non-JSON/empty response (Expecting value: line 1 column 1 (char 0))."
  severity: blocker
  test: 1
  artifacts: []
  missing: []
