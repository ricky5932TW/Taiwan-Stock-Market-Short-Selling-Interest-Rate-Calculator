---
status: investigating
trigger: "Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors."
created: "2026-12-05T08:34:20Z"
updated: "2026-12-05T16:39:00Z"
---

## Current Focus
hypothesis: "Two separate root causes: (1) TWSE t13sa710 endpoint returns HTTP 307 Temporary Redirect after ~45 consecutive daily requests (rate limiting/throttling), which _http_get_json_with_retry does not retry because it only handles 429,500,502,503,504. (2) TPEx sblTrans endpoint at https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans returns 404 HTML page (not JSON) - the endpoint may have been deprecated, moved, or changed API format."
test: "Verified live: TWSE endpoint works now (returns JSON), but returned 307 during test. TPEx endpoint returns 404 HTML for all tested URL variants. Need to fix retry logic for 3xx redirects and find correct TPEx endpoint or add fallback."
expecting: "Fix _http_get_json_with_retry to handle 307 redirects (follow or retry). Find working TPEx SBL API endpoint or document that TPEx SBL data is unavailable via this endpoint."
next_action: "Apply fix for TWSE 307 handling in _http_get_json_with_retry; investigate TPEx endpoint alternatives"

## Symptoms
expected: Live HTTP responses from TWSE t13sa710, TPEx sblTrans, Yahoo v8 chart, and FinMind (or TWSE/TPEx margin fallback) parse cleanly into non-empty Parquet datasets with 100% raw cache traceability and zero schema-drift errors.
actual: Live smoke test failed on two upstream SBL endpoints: (1) test_tracer_slice_live_smoke failed twice consecutively at 2025-03-18 (after 45 cached days) with HTTP 307 Temporary Redirect from TWSE t13sa710 (not retried by _http_get_json_with_retry); (2) fetch_sbl_day_tpex('2025-03-18') failed with JSONDecodeError (Expecting value: line 1 column 1 (char 0)) from https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans?l=zh-tw&d=114/03/18&o=json. Yahoo OHLCV, FinMind stock/market margin, and single-day TWSE SBL passed.
errors: UpstreamError: HTTP 307 from https://www.twse.com.tw/rwd/zh/lending/t13sa710?response=json&startDate=20250318&endDate=20250318&stockNo=2330: Temporary Redirect; UpstreamError: Upstream request failed for https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans?l=zh-tw&d=114/03/18&o=json: Expecting value: line 1 column 1 (char 0)
reproduction: Test 1 in UAT
started: Discovered during UAT

## Eliminated
- hypothesis: "TWSE endpoint is permanently broken"
  evidence: "Live test now returns 200 OK with valid JSON data for 2025-03-18. The 307 was likely temporary rate limiting after 45 consecutive requests."
  timestamp: "2026-12-05T16:36:28Z"
- hypothesis: "TPEx endpoint just needs different parameters"
  evidence: "Tested 10+ URL variants (openapi/v1/sbl_trans, web/sbl/sblTrans, web/stock/sbl/sblTrans, www/zh-tw/sbl/sblTrans with various param combinations). All return 404 HTML page. The endpoint appears to be deprecated or moved."
  timestamp: "2026-12-05T16:38:26Z"

## Evidence
- timestamp: "2026-12-05T16:35:10Z"
  checked: "src/sbl_calc/data/sbl_fetcher.py _http_get_json_with_retry function (lines 131-164)"
  found: "Retry logic only handles HTTP codes 429, 500, 502, 503, 504. HTTP 307 Temporary Redirect is NOT retried. The function raises UpstreamError immediately on 307."
  implication: "TWSE endpoint likely started rate-limiting after 45 consecutive daily requests, returning 307 redirect (possibly to a rate limit page or different endpoint). The retry logic doesn't handle 3xx redirects."

- timestamp: "2026-12-05T16:35:15Z"
  checked: "Cached TWSE files in .pytest_cache/tmp/test_tracer_slice_live_smoke0/raw/sbl/twse/"
  found: "45 cached days from 2025-01-02 to 2025-03-17 (all successful). No file for 2025-03-18 (failure point)."
  implication: "Test ran for 45 consecutive trading days successfully, then failed on day 46. This strongly suggests rate limiting/throttling by TWSE after sustained access."

- timestamp: "2026-12-05T16:36:28Z"
  checked: "Live TWSE endpoint test (2025-03-18 with stockNo=2330)"
  found: "Returns 200 OK with valid JSON: {\"stat\":\"OK\",\"data\":[[...]],\"fields\":[...]}"
  implication: "TWSE endpoint is functional now. The 307 was transient rate limiting. Need to handle 3xx redirects in retry logic."

- timestamp: "2026-12-05T16:36:34Z"
  checked: "Live TPEx endpoint test (https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans?l=zh-tw&d=114/03/18&o=json)"
  found: "Returns 200 OK but with HTML 404 page (DOCTYPE html, title '404 - Page Not Found')"
  implication: "TPEx sblTrans endpoint at this URL returns HTML error page instead of JSON. JSONDecodeError at char 0 confirms empty/invalid JSON response."

- timestamp: "2026-12-05T16:37:39Z"
  checked: "Multiple TPEx endpoint variants (openapi/v1/sbl_trans, web/sbl/sblTrans, web/stock/sbl/sblTrans, api/v1/sbl, etc.)"
  found: "All return either 404 HTML page or a generic HTML page (not JSON). No working JSON API endpoint found for TPEx SBL transactions."
  implication: "TPEx SBL transaction endpoint may have been deprecated, moved to a different path, or require authentication. The current code's endpoint is non-functional."

## Resolution
root_cause: "Two independent issues: (1) TWSE t13sa710: _http_get_json_with_retry doesn't handle HTTP 307 Temporary Redirect (rate limiting response after ~45 consecutive requests). The retry logic only covers 429,500,502,503,504. (2) TPEx sblTrans: The endpoint https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans returns 404 HTML page - the API endpoint appears to be deprecated or moved. No working JSON endpoint found for TPEx SBL daily transactions."
fix: "1. Update _http_get_json_with_retry in sbl_fetcher.py to handle 3xx redirects (301,302,307,308) by either following the redirect or retrying with backoff. 2. For TPEx, either find the correct current API endpoint or add a fallback mechanism (e.g., skip TPEx with warning, or use TWSE-only data with clear provenance marking)."
verification: "PENDING — no post-fix live run has been executed. The 01-04-SUMMARY.md has been rewritten as a DRAFT pre-execution record; it will be finalized only after `RUN_LIVE_SMOKE=1 python -m pytest tests/test_tracer_e2e.py::test_tracer_slice_live_smoke -xvs` actually runs and produces non-empty Parquet with the expected per-market provenance."
files_changed: ["src/sbl_calc/data/sbl_fetcher.py"]

## Planner Probe Evidence (2026-12-05, revision iteration 1)

Bounded read-only HTTP probes executed by the planner to determine whether a working TPEx SBL JSON endpoint exists. All probes used `Invoke-WebRequest -UseBasicParsing` with a 10–12 s timeout. No CAPTCHA or anti-bot challenge was encountered, solved, or bypassed.

| URL | HTTP | Content-Type | Body |
|-----|------|--------------|------|
| `https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans?l=zh-tw&d=114/03/18&o=json` | 200 | `text/html` | 404 HTML page (title `404 - 證券櫃檯買賣中心`) |
| `https://www.tpex.org.tw/www/zh-tw/sbl/sblTrade?l=zh-tw&d=114/03/18&o=json` | 200 | `text/html` | 404 HTML page (len 9954) |
| `https://www.tpex.org.tw/www/zh-tw/sbl/transactions?l=zh-tw&d=114/03/18&o=json` | 200 | `text/html` | 404 HTML page (len 9954) |
| `https://www.tpex.org.tw/www/zh-tw/sbl/daily?l=zh-tw&d=114/03/18&o=json` | 200 | `text/html` | 404 HTML page (len 9954) |
| `https://www.tpex.org.tw/www/zh-tw/sbl/securities?l=zh-tw&d=114/03/18&o=json` | 200 | `text/html` | 404 HTML page (len 9954) |
| `https://www.tpex.org.tw/openapi/v1/tpex_sbl` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/openapi/v1/sbl` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/openapi/v1/tpex_sbl_transactions` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/openapi/v1/mkt_quotes` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/openapi/v1/sbl_transactions` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/openapi/v1/sbl_trading` | 200 | `text/html` | SPA shell (len 23219) |
| `https://www.tpex.org.tw/www/zh-tw/margin/balance?l=zh-tw&d=114/03/18&o=json` | 200 | `application/json;charset=UTF-8` | **Valid JSON** — real margin data (len 107470) |
| `https://www.tpex.org.tw/www/zh-tw/mainboard/trading/margin-trading/sbl.html` | 200 | `text/html` | Redirects to `/www/home/opError?lang=zh-tw` |

**Conclusion:** The TPEx www host serves JSON when the path is valid (proven by `/margin/balance`), but every SBL-specific path returns an HTML 404 page. The TPEx SBL public JSON endpoint is unavailable as of 2026-12-05. This is an external constraint that the planner cannot resolve; it is surfaced as Task 1 `checkpoint:decision` in the revised 01-04-PLAN.md, requiring the user to either supply an alternate official source (Option A) or formally amend D-01 to TWSE-only scope with a D-11 decision record (Option B).