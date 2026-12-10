#!/usr/bin/env python3
"""股票出借利息計算機 — local static file server + live SBL inference API (Phase 5, SYST-01 / SYST-02).

Architecture reused from 投資決策平台/server.py (ThreadingHTTPServer + SimpleHTTPRequestHandler,
in-memory TTL cache, negative cache, UpstreamError degradation, standard-library HTTP).

Run:
  python server.py
  python server.py --port 4174

Endpoints:
  GET /                    Static frontend (site/public/index.html)
  GET /api/health          Server, static assets, and preloaded model health check
  GET /api/quote?symbol=   Live TW stock quote (Yahoo Finance v8 chart API + TTL cache)
  GET /api/infer?symbol=   Live SBL lending rate inference (Phase 2-3 pre-trained models)

No model training endpoints exist in v1 (D-02).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sbl_calc.config import PipelineConfig
from sbl_calc.data.db_cache import DbCache, open_db_cache
from sbl_calc.inference import (
    ModelLoadError,
    load_models,
    normalize_tw_symbol,
    run_inference,
)

STATIC_DIR = ROOT / "site" / "public"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4174
CACHE_TTL = 60.0
INFER_CACHE_TTL = 120.0
NEGATIVE_CACHE_TTL = 60.0
UPSTREAM_TIMEOUT = 10.0
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
YAHOO_HOSTS = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, float, Any]] = {}  # key -> (ts, ttl, value)
_resolved_yahoo_lock = threading.Lock()
_resolved_yahoo: dict[str, str] = {}

_model_status_lock = threading.Lock()
_model_status: dict[str, Any] = {
    "ready": False,
    "model_version": None,
    "error": None,
}

_db_store_lock = threading.Lock()
_db_store: DbCache | None = None
_db_store_path: Path | None = None


def _get_db_store() -> DbCache | None:
    """Lazy DB singleton resolving PipelineConfig path each call (env honored)."""
    global _db_store, _db_store_path
    try:
        resolved = PipelineConfig().resolved_db_path()
    except Exception:
        return None
    if resolved is None:
        return None
    with _db_store_lock:
        if _db_store is not None and _db_store_path == resolved:
            return _db_store
        store = open_db_cache(resolved)
        if store is None or not store.is_available():
            _db_store = None
            _db_store_path = resolved
            return None
        _db_store = store
        _db_store_path = resolved
        return _db_store


def _reset_db_store() -> None:
    """Clear the DB singleton (test / restart-simulation hook)."""
    global _db_store, _db_store_path
    with _db_store_lock:
        _db_store = None
        _db_store_path = None


class UpstreamError(Exception):
    """Raised when an upstream market data API fails or returns an error."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _http_text(
    url: str,
    extra_headers: dict[str, str] | None = None,
    timeout: float = UPSTREAM_TIMEOUT,
) -> str:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_json(
    url: str,
    extra_headers: dict[str, str] | None = None,
    timeout: float = UPSTREAM_TIMEOUT,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    raw = _http_text(url, extra_headers=headers, timeout=timeout)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise UpstreamError(502, f"Unexpected non-object JSON from {url}")
    return data


def _cache_set(key: str, val: Any, ttl: float) -> None:
    with _cache_lock:
        _cache[key] = (time.monotonic(), ttl, val)


def _cache_get(key: str) -> tuple[bool, Any]:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < hit[1]:
            return True, hit[2]
    return False, None


def _round_num(v: Any, nd: int = 4) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def fetch_yahoo_chart(ysym: str, interval: str = "1d", rng: str = "5d") -> dict[str, Any]:
    """Fetch Yahoo Finance v8 chart JSON with host failover, 429/5xx retry, and TTL cache."""
    key = f"yahoo:{ysym}|{interval}|{rng}"
    found, cached_val = _cache_get(key)
    if found:
        return cached_val

    _store = _get_db_store()
    if _store is not None:
        _hit = _store.get_raw("server_yahoo_chart", f"{ysym}|{interval}|{rng}", max_age_sec=CACHE_TTL)
        if isinstance(_hit, dict) and isinstance(_hit.get("result"), dict):
            _cache_set(key, _hit["result"], CACHE_TTL)
            return _hit["result"]

    q = urllib.parse.urlencode(
        {"interval": interval, "range": rng, "includePrePost": "false", "events": "div,split"}
    )
    path = f"/v8/finance/chart/{urllib.parse.quote(ysym, safe='')}?{q}"
    last_err: Exception | None = None
    data: dict[str, Any] | None = None

    for host in YAHOO_HOSTS:
        for attempt in range(2):
            try:
                data = _http_json(host + path, timeout=UPSTREAM_TIMEOUT)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise UpstreamError(404, f"unknown symbol {ysym}") from exc
                if exc.code in RETRYABLE_HTTP_CODES and attempt == 0:
                    time.sleep(0.3)
                    last_err = exc
                    continue
                if exc.code == 429:
                    raise UpstreamError(429, f"rate limited by upstream for {ysym}") from exc
                last_err = exc
                break
            except Exception as exc:
                last_err = exc
                break
        if data is not None:
            break

    if data is None:
        raise UpstreamError(502, f"upstream fetch failed for {ysym}: {last_err}")

    chart = data.get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        code = 404 if str(err.get("code") or "").lower() == "not found" else 502
        raise UpstreamError(code, f"{ysym}: {err.get('description') or err.get('code')}")
    result = (chart.get("result") or [None])[0]
    if not isinstance(result, dict):
        raise UpstreamError(404, f"no data for {ysym}")

    _cache_set(key, result, CACHE_TTL)
    _s2 = _get_db_store()
    if _s2 is not None:
        _s2.put_raw("server_yahoo_chart", f"{ysym}|{interval}|{rng}", {"result": result})
    return result


def _parse_bars(result: dict[str, Any]) -> list[dict[str, Any]]:
    meta = result.get("meta") or {}
    tz = timezone(timedelta(seconds=int(meta.get("gmtoffset") or 0)))
    ts = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    opens, highs, lows, closes, vols = (
        quote.get(k) or [] for k in ("open", "high", "low", "close", "volume")
    )

    def _ok(x: Any) -> bool:
        return isinstance(x, (int, float)) and math.isfinite(x) and x > 0

    by_date: dict[str, dict[str, Any]] = {}
    for i, t in enumerate(ts):
        if t is None:
            continue
        op = opens[i] if i < len(opens) else None
        hi = highs[i] if i < len(highs) else None
        lo = lows[i] if i < len(lows) else None
        cl = closes[i] if i < len(closes) else None
        if not (_ok(op) and _ok(hi) and _ok(lo) and _ok(cl)):
            continue
        vol = vols[i] if i < len(vols) else None
        d = datetime.fromtimestamp(int(t), tz).strftime("%Y-%m-%d")
        by_date[d] = {
            "date": d,
            "time": int(t),
            "open": _round_num(op),
            "high": _round_num(max(hi, op, cl)),
            "low": _round_num(min(lo, op, cl)),
            "close": _round_num(cl),
            "volume": int(vol) if isinstance(vol, (int, float)) and math.isfinite(vol) and vol > 0 else 0,
        }
    return [by_date[d] for d in sorted(by_date)]


def resolve_tw_yahoo(norm_symbol: str) -> str:
    """Resolve a validated Taiwan symbol to its Yahoo Finance ticker (.TW -> .TWO)."""
    with _resolved_yahoo_lock:
        if norm_symbol in _resolved_yahoo:
            return _resolved_yahoo[norm_symbol]
    _store = _get_db_store()
    if _store is not None:
        _hit = _store.get_raw("server_yahoo_resolve", norm_symbol)
        if isinstance(_hit, dict) and isinstance(_hit.get("symbol"), str):
            with _resolved_yahoo_lock:
                _resolved_yahoo[norm_symbol] = _hit["symbol"]
            return _hit["symbol"]
    candidates = [f"{norm_symbol}.TW", f"{norm_symbol}.TWO"]
    last: UpstreamError | None = None
    for cand in candidates:
        try:
            if _parse_bars(fetch_yahoo_chart(cand, "1d", "5d")):
                with _resolved_yahoo_lock:
                    _resolved_yahoo[norm_symbol] = cand
                _s3 = _get_db_store()
                if _s3 is not None:
                    _s3.put_raw("server_yahoo_resolve", norm_symbol, {"symbol": cand})
                return cand
            last = UpstreamError(404, f"no data for {cand}")
        except UpstreamError as exc:
            if exc.status != 404:
                raise
            last = exc
    raise UpstreamError(404, f"unknown symbol {norm_symbol}") from last


def build_quote(norm_symbol: str) -> dict[str, Any]:
    """Fetch live quote for a Taiwan symbol with TTL and negative caching."""
    cache_key = f"quote:{norm_symbol}"
    found, cached_val = _cache_get(cache_key)
    if found:
        return cached_val

    try:
        ysym = resolve_tw_yahoo(norm_symbol)
        result = fetch_yahoo_chart(ysym, "1d", "5d")
        meta = result.get("meta") or {}
        bars = _parse_bars(result)
        tzoff = int(meta.get("gmtoffset") or 28800)
        tz = timezone(timedelta(seconds=tzoff))
        spot = meta.get("regularMarketPrice")
        mtime = meta.get("regularMarketTime")
        if spot is None and bars:
            spot = bars[-1]["close"]
        if mtime is None and bars:
            mtime = bars[-1]["time"]
        mdate = datetime.fromtimestamp(mtime, tz).strftime("%Y-%m-%d") if mtime else None
        prev = None
        if bars:
            if bars[-1]["date"] == mdate and len(bars) >= 2:
                prev = bars[-2]["close"]
            elif bars[-1]["date"] != mdate:
                prev = bars[-1]["close"]
        if prev is None:
            prev = meta.get("previousClose") or meta.get("chartPreviousClose")
        chg = (spot - prev) if (spot is not None and prev) else None
        updated = datetime.fromtimestamp(mtime, tz) if mtime else None
        payload = {
            "ok": True,
            "available": True,
            "symbol": norm_symbol,
            "yahooSymbol": ysym,
            "name": meta.get("shortName") or meta.get("longName") or ysym,
            "exchange": meta.get("fullExchangeName") or meta.get("exchangeName") or "TWSE/TPEx",
            "currency": meta.get("currency") or "TWD",
            "spot": _round_num(spot, 2),
            "prevClose": _round_num(prev, 2),
            "chg": _round_num(chg, 2),
            "chgPct": _round_num(chg / prev * 100.0, 2) if chg is not None and prev else None,
            "volume": meta.get("regularMarketVolume"),
            "updatedAt": updated.isoformat() if updated else None,
            "updatedAtLocal": updated.strftime("%m-%d %H:%M") if updated else None,
            "source": "Yahoo Finance",
        }
        _cache_set(cache_key, payload, CACHE_TTL)
        return payload
    except Exception as exc:
        degraded = {
            "ok": True,
            "available": False,
            "symbol": norm_symbol,
            "reason": f"即時報價暫時無法取得 ({exc})",
            "source": "Yahoo Finance (degraded)",
        }
        _cache_set(cache_key, degraded, NEGATIVE_CACHE_TTL)
        return degraded


def preload_models() -> dict[str, Any]:
    """Load Phase 2-3 model artifacts once at server startup (T-05-07)."""
    try:
        loaded = load_models()
        status = {
            "ready": True,
            "model_version": loaded["model_version"],
            "error": None,
        }
    except ModelLoadError as exc:
        status = {
            "ready": False,
            "model_version": None,
            "error": str(exc),
        }
    with _model_status_lock:
        _model_status.update(status)
    return dict(status)


def get_health_payload() -> dict[str, Any]:
    with _model_status_lock:
        mstat = dict(_model_status)
    try:
        _hs = _get_db_store()
        _db_info: dict[str, Any] = _hs.stats() if (_hs is not None and _hs.is_available()) else {"enabled": False}
    except Exception:
        _db_info = {"enabled": False}
    return {
        "ok": True,
        "service": "sbl-lending-rate-calculator",
        "static_dir_exists": STATIC_DIR.is_dir(),
        "model_ready": bool(mstat["ready"]),
        "model_version": mstat["model_version"],
        "model_error": mstat["error"],
        "training_enabled": False,
        "db_cache": _db_info,
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


def _infer_with_cache(
    norm_symbol: str,
    *,
    use_live_fetch: bool = True,
    rate_haircut: float = 1.0,
) -> dict[str, Any]:
    clamped_haircut = round(max(0.50, min(1.00, float(rate_haircut))), 4)
    cache_key = f"infer:{norm_symbol}:{int(use_live_fetch)}:{clamped_haircut:.4f}"
    found, cached_val = _cache_get(cache_key)
    if found:
        out = dict(cached_val)
        out["cached"] = True
        return out

    result = run_inference(
        norm_symbol,
        use_live_fetch=use_live_fetch,
        rate_haircut=clamped_haircut,
    )
    # Keep _model_status in sync on lazy load (e.g. when server started with --no-preload).
    is_model_err = (
        result.get("status") == "error"
        and (result.get("source") or {}).get("model") == "error"
    )
    if is_model_err:
        with _model_status_lock:
            _model_status.update(
                {
                    "ready": False,
                    "model_version": None,
                    "error": result.get("reason"),
                }
            )
    elif result.get("model_version"):
        with _model_status_lock:
            _model_status.update(
                {
                    "ready": True,
                    "model_version": result.get("model_version"),
                    "error": None,
                }
            )

    ttl = INFER_CACHE_TTL if result.get("available") else NEGATIVE_CACHE_TTL
    _cache_set(cache_key, result, ttl)
    out = dict(result)
    out["cached"] = False
    return out


class SblRequestHandler(SimpleHTTPRequestHandler):
    """Serves static files under site/public/ and JSON endpoints under /api/*."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[sbl-server] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _is_safe_static_path(self, raw_path: str) -> bool:
        """Prevent directory traversal outside site/public/ (T-05-SC)."""
        decoded = urllib.parse.unquote(raw_path)
        if ".." in decoded.split("/") or "\\" in decoded:
            return False
        rel = decoded.lstrip("/") or "index.html"
        static_root = STATIC_DIR.resolve()
        target = (static_root / rel).resolve()
        return target == static_root or static_root in target.parents

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if route == "/api/health":
            self._send_json(200, get_health_payload())
            return

        if route == "/api/quote":
            raw_sym = (qs.get("symbol") or [""])[0]
            try:
                norm = normalize_tw_symbol(raw_sym)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "available": False, "reason": str(exc)})
                return
            self._send_json(200, build_quote(norm))
            return

        if route == "/api/infer":
            raw_sym = (qs.get("symbol") or [""])[0]
            try:
                norm = normalize_tw_symbol(raw_sym)
            except ValueError as exc:
                self._send_json(
                    400,
                    {
                        "symbol": raw_sym,
                        "available": False,
                        "status": "error",
                        "reason": str(exc),
                        "horizons": {},
                        "quantile_strategies": {},
                    },
                )
                return
            live_flag = (qs.get("live") or ["1"])[0].strip().lower() not in {"0", "false", "no"}
            raw_haircut = (qs.get("haircut") or qs.get("rate_haircut") or ["1.0"])[0].strip()
            try:
                haircut_val = float(raw_haircut)
                if not math.isfinite(haircut_val):
                    raise ValueError("non-finite haircut")
            except ValueError:
                self._send_json(
                    400,
                    {
                        "symbol": norm,
                        "available": False,
                        "status": "error",
                        "reason": f"無效的利率折扣參數 haircut={raw_haircut!r}（須為 0.50–1.00 之間數值）",
                        "horizons": {},
                        "quantile_strategies": {},
                    },
                )
                return
            try:
                payload = _infer_with_cache(
                    norm,
                    use_live_fetch=live_flag,
                    rate_haircut=haircut_val,
                )
                is_model_err = (
                    payload.get("status") == "error"
                    and (payload.get("source") or {}).get("model") == "error"
                )
                http_status = 503 if is_model_err else 200
                self._send_json(http_status, payload)
            except ModelLoadError as exc:
                with _model_status_lock:
                    _model_status.update({"ready": False, "model_version": None, "error": str(exc)})
                self._send_json(
                    503,
                    {
                        "symbol": norm,
                        "available": False,
                        "status": "error",
                        "reason": f"模型載入失敗：{exc}",
                        "horizons": {},
                        "quantile_strategies": {},
                        "source": {"sbl": "none", "price": "none", "margin": "none", "model": "error"},
                    },
                )
            except Exception as exc:
                self._send_json(
                    500,
                    {
                        "symbol": norm,
                        "available": False,
                        "status": "error",
                        "reason": f"伺服器推論過程發生未預期錯誤: {exc}",
                        "horizons": {},
                        "quantile_strategies": {},
                    },
                )
            return

        if route.startswith("/api/"):
            self._send_json(404, {"ok": False, "error": f"unknown endpoint: {route}"})
            return

        if not self._is_safe_static_path(route):
            self.send_error(403, "Forbidden")
            return

        super().do_GET()


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    preload: bool = True,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance (supports port=0 for tests)."""
    if preload:
        preload_models()
    handler_cls = partial(SblRequestHandler)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    httpd.daemon_threads = True
    return httpd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="股票出借利息計算機 本地推論伺服器")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument("--no-preload", action="store_true", help="Skip preloading models at startup")
    args = parser.parse_args(argv)

    if not STATIC_DIR.is_dir():
        sys.stderr.write(f"[sbl-server] WARNING: static directory missing: {STATIC_DIR}\n")

    httpd = create_server(host=args.host, port=args.port, preload=not args.no_preload)
    actual_host, actual_port = httpd.server_address[:2]
    health = get_health_payload()
    sys.stderr.write(
        f"[sbl-server] Listening on http://{actual_host}:{actual_port}/ "
        f"(model_ready={health['model_ready']}, version={health['model_version']})\n"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sys.stderr.write("\n[sbl-server] Shutting down...\n")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
