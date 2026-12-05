# Phase 01-04 Summary: HTTP Resilience Hardening (G-01-1 Gap Closure)

> **Status: DRAFT — pending post-fix live run.**
>
> This file is a pre-execution record written by the planner during revision iteration 1 (2026-12-05).
> It describes what the revised plan **intends** to change and how completion **will be** verified.
> It makes **no** claim that the changes have been applied or that G-01-1 is resolved.
> The executor MUST replace the "Pending" markers below with real command output after the
> post-fix live run actually executes, and MUST NOT flip the status to `complete` until then.
>
> **This draft supersedes the prior revision**, which incorrectly asserted "G-01-1 resolved"
> and "All 26 tests pass" while (a) the live smoke test was still skipped, (b) the TPEx
> endpoint still returned HTTP 200 + HTML 404, and (c) `run_tracer_slice` only invoked the
> TWSE fetcher — none of which constituted resolution of G-01-1.

## Scope of this revision

G-01-1 has two independent root causes with very different blast radii:

| Root cause | Owner | Resolution path |
|------------|-------|-----------------|
| TWSE `t13sa710` returns HTTP 307 after ~45 consecutive daily requests; `_http_get_json_with_retry` did not handle redirects or `Retry-After` | Code fix | Task 2 of the revised plan |
| TPEx `sblTrans` public JSON endpoint is dead — every variant under `www.tpex.org.tw/www/zh-tw/sbl/*` returns HTTP 200 with an HTML 404 body (verified 2026-12-05 by planner read-only probes) | **External constraint + human decision** | Task 1 blocking `checkpoint:decision` |

The plan also removes the module-global `_daily_request_count` / `_daily_request_date` circuit
breaker introduced in the prior (uncommitted) revision. A process-wide 100-requests-per-day
counter is incompatible with the DATA-01 full-market scope (~1500 requests for a 3-year
TWSE+TPEx backfill) and can brick a test session until midnight.

## Intended changes (not yet applied)

### 1. `src/sbl_calc/data/sbl_fetcher.py`
- Remove `_check_circuit_breaker`, `_daily_request_count`, `_daily_request_date`, and the `max_daily_requests` parameter from all functions.
- Remove 302/307 from `RETRYABLE_STATUS_CODES`; rely on `urllib.request.urlopen`'s default same-origin auto-follow.
- After auto-follow, compare `resp.geturl()` origin to the original URL; refuse cross-origin redirects with `UpstreamError(502)`.
- Validate `Content-Type: application/json` on the **final** response before parsing; raise `UpstreamError(502)` naming the final URL and content-type on mismatch.
- Honor `Retry-After` on 429/503 with a configurable `max_backoff_sec` cap.
- Detect CAPTCHA / Turnstile / challenge-platform markers in the response body and abort with `UpstreamError(403)` — never solve, bypass, or wait out anti-bot challenges.
- `fetch_sbl_day_tpex` logs a WARNING with URL + status + provenance on exhausted retries, then re-raises; the caller decides whether to abort or record a TPEx skip.

### 2. `src/sbl_calc/config.py`
- Remove `max_daily_requests`.
- Optionally add `max_backoff_sec: float = 30.0`.

### 3. `src/sbl_calc/pipeline.py`
- `run_tracer_slice` either calls **both** `fetch_sbl_day_twse` and `fetch_sbl_day_tpex` (Task 1 Option A) **or** records `summary["tpex_provenance"] = {"status": "skipped", "decision_ref": "D-11", ...}` (Option B).
- Add `summary["sbl_markets_fetched"]` and `summary["sbl_rows_by_market"]`.

### 4. `tests/test_tracer_e2e.py`
- New behavior tests: real auto-follow via a stdlib `http.server` stub (307 → 200), Retry-After honored, non-JSON-after-redirect raises, no module-global counter, per-source throttle is non-fatal, backfill scope.
- Rewrite `test_tracer_slice_live_smoke` with **real asserts** on `sbl_markets_fetched` and `tpex_provenance` (Option B) or `sbl_rows_by_market["TPEx"] > 0` (Option A); delete every comments-only "resilience assertion".
- Remove `test_http_get_json_with_retry_circuit_breaker` (the circuit breaker no longer exists).

### 5. `tests/test_ingestion_and_quality.py`
- Add per-source throttle / non-fatal-throttle regression tests covering a ~2-week backfill window.

### 6. `.planning/phases/01-data-pipeline/01-UAT.md`
- **If and only if** Task 1 Option B is chosen: amend the G-01-1 `truth:` string to drop the TPEx clause and add `scope_amendment: D-11` to the gap entry, in the same commit as the code change.

### 7. `.planning/debug/live-smoke-test-sbl-endpoints.md`
- Append the 2026-12-05 planner probe evidence (URL → status → content-type table) to `## Evidence`.
- Fill `## Resolution.verification` with the post-fix live run output once it exists.

## Verification plan (pending execution)

The executor will run, in order:

1. **Offline gate** (must pass before any live run):
   ```
   python -m pytest tests/test_tracer_e2e.py tests/test_ingestion_and_quality.py -xvs -k "not live_smoke"
   ```
   Expected: all pre-existing offline tests + the six new behavior tests pass.

2. **Circuit-breaker removal gate**:
   ```
   grep -rn "_check_circuit_breaker|_daily_request_count|_daily_request_date|max_daily_requests" src/ tests/
   ```
   Expected: zero hits outside comments.

3. **Post-fix live run** (the only check that can close G-01-1):
   ```
   RUN_LIVE_SMOKE=1 python -m pytest tests/test_tracer_e2e.py::test_tracer_slice_live_smoke -xvs
   ```
   Expected artifacts:
   - Non-empty Parquet at `summary["parquet_path"]`.
   - `summary["sbl_markets_fetched"]` matches the Task 1 decision (`["TWSE","TPEx"]` for Option A, `["TWSE"]` for Option B).
   - Option A: `summary["sbl_rows_by_market"]["TPEx"] > 0`.
   - Option B: `summary["tpex_provenance"]["status"] == "skipped"` with `decision_ref == "D-11"`.
   - 100% raw cache traceability; zero schema-drift errors.

   **Live run output:** _Pending — to be pasted here by the executor._

## What this summary does NOT claim

- It does **not** claim G-01-1 is resolved.
- It does **not** claim any test suite has been run after this revision.
- It does **not** claim the TPEx endpoint works; the planner's 2026-12-05 probes confirm it does not.
- It does **not** authorize silently dropping TPEx from DATA-01 scope — that requires the Task 1 human decision.

## Blocker carried forward

DATA-01 requires full-market TWSE+TPEx near-3-year SBL data. The TPEx public SBL JSON endpoint
is unavailable as of 2026-12-05. Until the user picks Task 1 Option A (alternate official source)
or Option B (formal scope amendment with D-11), G-01-1 **cannot** be marked resolved and Phase 1
**cannot** transition to Phase 2.
