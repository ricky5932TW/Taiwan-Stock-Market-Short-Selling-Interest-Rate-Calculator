---
status: testing
phase: 01-data-pipeline
source: [01-VERIFICATION.md]
started: 2026-12-05T07:24:15Z
updated: 2026-12-05T07:24:15Z
---

## Current Test

number: 1
name: Run live upstream smoke test against TWSE, TPEx, Yahoo Finance, and FinMind endpoints (e.g., opt-in tests/test_tracer_e2e.py::test_tracer_slice_live_smoke and a short-window python -m sbl_calc.pipeline run without --offline-cache-only).
expected: |
  Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors.
awaiting: user response

## Tests

### 1. Run live upstream smoke test against TWSE, TPEx, Yahoo Finance, and FinMind endpoints (e.g., opt-in tests/test_tracer_e2e.py::test_tracer_slice_live_smoke and a short-window python -m sbl_calc.pipeline run without --offline-cache-only).
expected: Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors.
result: [pending]

## Summary

total: 1
passed: 0
issues: 0
pending: 1
skipped: 0
blocked: 0

## Gaps
