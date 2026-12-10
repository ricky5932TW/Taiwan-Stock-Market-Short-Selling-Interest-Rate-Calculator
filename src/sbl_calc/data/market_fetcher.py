"""Free market OHLCV (Yahoo Finance) and margin balance (FinMind + TWSE/TPEx fallback) fetchers with atomic disk cache (D-06, D-10, T-01-02, T-01-05, T-01-06)."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sbl_calc.cache import (
    CacheCheckpointLedger,
    atomic_write_json,
    atomic_write_parquet,
    read_json,
    safe_cache_path,
    validate_date_key,
    validate_symbol_key,
)
from sbl_calc.config import PipelineConfig
from sbl_calc.data.db_cache import open_db_cache, resolve_db_path
from sbl_calc.data.sbl_fetcher import (
    DEFAULT_TIMEOUT_SEC,
    USER_AGENT,
    UpstreamError,
    to_roc_date,
)

YAHOO_HOSTS: tuple[str, ...] = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TWSE_MARGIN_URL = "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN"
TPEX_MARGIN_URL = "https://www.tpex.org.tw/www/zh-tw/margin/balance"
WARMUP_CALENDAR_DAYS: int = 400

SYMBOL_MAP: dict[str, str] = {
    "TXF": "^TWII",
    "TAIEX": "^TWII",
    "TWII": "^TWII",
    "SOX": "^SOX",
    "SPX": "^GSPC",
    "GSPC": "^GSPC",
    "NDX": "^NDX",
    "DJI": "^DJI",
    "USD/TWD": "TWD=X",
    "USDTWD": "TWD=X",
    "US10Y": "^TNX",
    "TNX": "^TNX",
    "VIX": "^VIX",
}

YAHOO_BAR_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
STOCK_MARGIN_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "margin_balance",
    "short_sale_balance",
    "data_source",
)
MARKET_MARGIN_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "market_margin_balance_bn",
    "data_source",
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_resolved_yahoo: dict[str, str] = {}
_resolved_yahoo_lock = threading.Lock()
_path_locks_guard = threading.Lock()
_path_locks: dict[Path, threading.Lock] = {}
_ledger_guard = threading.Lock()
_shared_ledgers: dict[Path, CacheCheckpointLedger] = {}


def _path_lock(path: Path) -> threading.Lock:
    resolved = Path(path).resolve()
    with _path_locks_guard:
        lock = _path_locks.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _path_locks[resolved] = lock
        return lock


def _get_shared_ledger(ledger_path: Path) -> CacheCheckpointLedger:
    resolved = Path(ledger_path).resolve()
    with _ledger_guard:
        ledger = _shared_ledgers.get(resolved)
        if ledger is None or not resolved.exists():
            ledger = CacheCheckpointLedger(resolved)
            _shared_ledgers[resolved] = ledger
        return ledger


def compute_warmup_start_date(
    start_date: str, warmup_days: int = WARMUP_CALENDAR_DAYS
) -> str:
    """Extend start_date backward by warmup_days calendar days for 240-day rolling features."""
    base = date.fromisoformat(validate_date_key(start_date))
    return (base - timedelta(days=max(0, int(warmup_days)))).isoformat()


def _iter_weekdays(start_date: str, end_date: str) -> list[str]:
    start = date.fromisoformat(validate_date_key(start_date))
    end = date.fromisoformat(validate_date_key(end_date))
    if end < start:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")
    days: list[str] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def _parse_number(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip().replace(",", "").replace("%", "")
    if not text or text in {"-", "--", "N/A", "null", "None"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _normalize_raw_symbol(symbol: str) -> str:
    """Normalize exchange-prefixed or fullwidth Taiwan/international symbols."""
    s = unicodedata.normalize("NFKC", symbol).strip().upper()
    s = re.sub(r"\s*:\s*", ":", s)
    m = re.fullmatch(r"(?:TYO|TSE|JP|JPX):([0-9A-Z]{4})", s)
    if m:
        return f"{m.group(1)}.T"
    m = re.fullmatch(r"(?:TW|TWSE|TPE):(\d{4,6}[A-Z]?)", s)
    if m:
        return f"{m.group(1)}.TW"
    m = re.fullmatch(r"(?:TWO|TPEX|OTC):(\d{4,6}[A-Z]?)", s)
    if m:
        return f"{m.group(1)}.TWO"
    m = re.fullmatch(r"([0-9A-Z]{4})\.(?:JP|TYO|TSE|JPX)", s)
    if m:
        return f"{m.group(1)}.T"
    if re.fullmatch(r"\d(?=[0-9A-Z]*[A-Z])[0-9A-Z]{3}", s):
        return f"{s}.T"
    return s


def _bare_tw_symbol(symbol: str) -> str:
    norm = _normalize_raw_symbol(symbol)
    if norm.endswith(".TWO"):
        norm = norm[:-4]
    elif norm.endswith(".TW"):
        norm = norm[:-3]
    return validate_symbol_key(norm)


def to_yahoo(symbol: str, market: str | None = None) -> str:
    """Convert a Taiwan or display symbol to its Yahoo Finance ticker using optional market hint."""
    s = _normalize_raw_symbol(symbol)
    if s in SYMBOL_MAP:
        return SYMBOL_MAP[s]
    if re.fullmatch(r"\d{4,6}[A-Z]?", s):
        if market and market.strip().upper() == "TPEX":
            return f"{s}.TWO"
        return f"{s}.TW"
    return s


def _http_get_json_with_retry(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 3,
    delay_sec: float = 0.35,
) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        if delay_sec > 0:
            time.sleep(delay_sec if attempt == 0 else delay_sec * (2**attempt))
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise UpstreamError(502, f"Unexpected non-object JSON from {url}")
            return payload
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise UpstreamError(404, f"Not found: {url}") from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                last_err = exc
                continue
            raise UpstreamError(exc.code, f"HTTP {exc.code} from {url}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                continue
            raise UpstreamError(502, f"Upstream request failed for {url}: {exc}") from exc
    raise UpstreamError(502, f"Upstream request failed for {url}: {last_err}")


def fetch_yahoo_chart(
    ysym: str,
    interval: str = "1d",
    rng: str = "5y",
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 3,
    delay_sec: float = 0.35,
) -> dict[str, Any]:
    """Fetch Yahoo Finance v8 chart JSON result with host failover and retry."""
    q = urllib.parse.urlencode(
        {
            "interval": interval,
            "range": rng,
            "includePrePost": "false",
            "events": "div,split",
        }
    )
    path = f"/v8/finance/chart/{urllib.parse.quote(ysym, safe='')}?{q}"
    last_err: Exception | None = None
    data: dict[str, Any] | None = None
    for host in YAHOO_HOSTS:
        try:
            data = _http_get_json_with_retry(
                host + path,
                timeout=timeout,
                max_retries=max_retries,
                delay_sec=delay_sec,
            )
            break
        except UpstreamError as exc:
            if exc.status in (404, 429):
                raise
            last_err = exc
    if data is None:
        raise UpstreamError(502, f"Yahoo chart fetch failed for {ysym}: {last_err}")

    chart = data.get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        code = 404 if str(err.get("code") or "").lower() == "not found" else 502
        raise UpstreamError(code, f"{ysym}: {err.get('description') or err.get('code')}")
    result = (chart.get("result") or [None])[0]
    if not isinstance(result, dict):
        raise UpstreamError(404, f"No chart data for {ysym}")
    return result


def _round_num(value: float | int | None, ndigits: int = 4) -> float | None:
    return None if value is None else round(float(value), ndigits)


def parse_bars(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Yahoo Finance chart result object into sorted OHLCV bar dicts."""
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
        date_str = datetime.fromtimestamp(int(t), tz).strftime("%Y-%m-%d")
        by_date[date_str] = {
            "date": date_str,
            "time": int(t),
            "open": _round_num(op),
            "high": _round_num(max(hi, op, cl)),
            "low": _round_num(min(lo, op, cl)),
            "close": _round_num(cl),
            "volume": (
                int(vol)
                if isinstance(vol, (int, float)) and math.isfinite(vol) and vol > 0
                else 0
            ),
        }
    return [by_date[d] for d in sorted(by_date)]


def resolve_yahoo(
    symbol: str,
    *,
    market: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 3,
    delay_sec: float = 0.35,
) -> str:
    """Resolve a Taiwan symbol to a live Yahoo ticker, preferring market hint (.TW / .TWO)."""
    norm = _normalize_raw_symbol(symbol)
    if norm in SYMBOL_MAP:
        return SYMBOL_MAP[norm]
    hint = market.strip().upper() if market else ""
    if re.fullmatch(r"\d{4,6}[A-Z]?", norm):
        cache_key = norm
        if hint == "TPEX":
            candidates = [f"{norm}.TWO", f"{norm}.TW"]
        else:
            candidates = [f"{norm}.TW", f"{norm}.TWO"]
    elif norm.endswith(".TW"):
        cache_key = norm
        candidates = [norm, norm[:-3] + ".TWO"]
    elif norm.endswith(".TWO"):
        cache_key = norm
        candidates = [norm, norm[:-4] + ".TW"]
    else:
        return norm

    with _resolved_yahoo_lock:
        if cache_key in _resolved_yahoo:
            return _resolved_yahoo[cache_key]

    last_err: UpstreamError | None = None
    for cand in candidates:
        try:
            if parse_bars(
                fetch_yahoo_chart(
                    cand,
                    "1d",
                    "5d",
                    timeout=timeout,
                    max_retries=max_retries,
                    delay_sec=delay_sec,
                )
            ):
                with _resolved_yahoo_lock:
                    _resolved_yahoo[cache_key] = cand
                return cand
            last_err = UpstreamError(404, f"No data for {cand}")
        except UpstreamError as exc:
            if exc.status != 404:
                raise
            last_err = exc
    raise UpstreamError(
        404, f"Unknown symbol {symbol} (tried {', '.join(candidates)})"
    ) from last_err


def yahoo_chart_cache_path(
    cache_dir: Path, symbol: str, *, interval: str = "1d", rng: str = "5y"
) -> Path:
    norm_sym = _bare_tw_symbol(symbol)
    safe_interval = validate_symbol_key(interval)
    safe_rng = validate_symbol_key(rng)
    return safe_cache_path(
        cache_dir, "yahoo", f"{norm_sym}_{safe_interval}_{safe_rng}.json"
    )


def finmind_stock_margin_cache_path(cache_dir: Path, stock_id: str) -> Path:
    norm_sym = _bare_tw_symbol(stock_id)
    return safe_cache_path(cache_dir, "finmind", "stock_margin", f"{norm_sym}.json")


def finmind_market_margin_cache_path(cache_dir: Path) -> Path:
    return safe_cache_path(cache_dir, "finmind", "market_margin.json")


def twse_margin_cache_path(cache_dir: Path, trade_date: str) -> Path:
    norm_date = validate_date_key(trade_date)
    return safe_cache_path(cache_dir, "twse_margin", f"{norm_date}.json")


def tpex_margin_cache_path(cache_dir: Path, trade_date: str) -> Path:
    norm_date = validate_date_key(trade_date)
    return safe_cache_path(cache_dir, "tpex_margin", f"{norm_date}.json")


def _filter_date_range(
    df: pd.DataFrame, start_date: str | None, end_date: str | None
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    if start_date:
        s = validate_date_key(start_date)
        out = out[out["trade_date"] >= s]
    if end_date:
        e = validate_date_key(end_date)
        out = out[out["trade_date"] <= e]
    return out.sort_values("trade_date").reset_index(drop=True)


def _read_fresh_json(cache_path: Path, max_age_sec: float | None = None) -> dict[str, Any] | None:
    if max_age_sec is not None and cache_path.is_file():
        try:
            age = time.time() - cache_path.stat().st_mtime
            if age > max_age_sec:
                return None
        except OSError:
            return None
    payload = read_json(cache_path)
    return payload if isinstance(payload, dict) else None


def fetch_yahoo_daily_bars(
    symbol: str,
    cache_dir: Path,
    *,
    market: str | None = None,
    rng: str = "5y",
    start_date: str | None = None,
    end_date: str | None = None,
    delay_sec: float = 0.35,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_age_sec: float | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars from Yahoo Finance with market-hint suffixing and atomic disk cache."""
    bare_sym = _bare_tw_symbol(symbol)
    cache_path = yahoo_chart_cache_path(Path(cache_dir), bare_sym, interval="1d", rng=rng)
    lock = _path_lock(cache_path)

    with lock:
        _resolved_ticker: str | None = None
        store = open_db_cache(resolve_db_path(Path(cache_dir), db_path))
        db_hit = store.get_raw("yahoo_chart", f"{bare_sym}|1d|{rng}", max_age_sec=max_age_sec) if store else None
        if isinstance(db_hit, dict):
            _res = store.get_raw("yahoo_resolve", bare_sym) if store else None
            if isinstance(_res, dict) and isinstance(_res.get("symbol"), str):
                with _resolved_yahoo_lock:
                    _resolved_yahoo[bare_sym] = _res["symbol"]
            payload = db_hit
        else:
            payload = _read_fresh_json(cache_path, max_age_sec=max_age_sec)
            if isinstance(payload, dict):
                if store:
                    store.put_raw("yahoo_chart", f"{bare_sym}|1d|{rng}", payload)
                    # upsert normalized from parsed bars (best-effort, no-op if unparseable)
                    try:
                        _co = payload.get("chart") if isinstance(payload, dict) else None
                        _rl = _co.get("result") if isinstance(_co, dict) else None
                        _bars = parse_bars(_rl[0]) if isinstance(_rl, list) and len(_rl) > 0 else parse_bars(payload if isinstance(payload, dict) else {})
                        if _bars:
                            _recs = [{"trade_date": b["date"], "symbol": bare_sym, "open": float(b["open"]), "high": float(b["high"]), "low": float(b["low"]), "close": float(b["close"]), "volume": int(b["volume"])} for b in _bars]
                            store.upsert_ohlcv_daily(pd.DataFrame.from_records(_recs, columns=list(YAHOO_BAR_COLUMNS)), source="yahoo")
                    except Exception:
                        pass
            else:
                payload = None
        if not isinstance(payload, dict):
            hint = market.strip().upper() if market else ""
            if hint in {"TWSE", "TPEX"}:
                primary = f"{bare_sym}.TWO" if hint == "TPEX" else f"{bare_sym}.TW"
                try:
                    payload = fetch_yahoo_chart(
                        primary,
                        "1d",
                        rng,
                        timeout=timeout,
                        max_retries=max_retries,
                        delay_sec=delay_sec,
                    )
                    with _resolved_yahoo_lock:
                        _resolved_yahoo[bare_sym] = primary
                    _resolved_ticker = primary
                except UpstreamError as exc:
                    if exc.status != 404:
                        raise
                    ysym = resolve_yahoo(
                        symbol,
                        market=market,
                        timeout=timeout,
                        max_retries=max_retries,
                        delay_sec=delay_sec,
                    )
                    payload = fetch_yahoo_chart(
                        ysym,
                        "1d",
                        rng,
                        timeout=timeout,
                        max_retries=max_retries,
                        delay_sec=delay_sec,
                    )
                    _resolved_ticker = ysym
            else:
                ysym = resolve_yahoo(
                    symbol,
                    market=market,
                    timeout=timeout,
                    max_retries=max_retries,
                    delay_sec=delay_sec,
                )
                payload = fetch_yahoo_chart(
                    ysym,
                    "1d",
                    rng,
                    timeout=timeout,
                    max_retries=max_retries,
                    delay_sec=delay_sec,
                )
                _resolved_ticker = ysym
            atomic_write_json(cache_path, payload)
            if store is not None and isinstance(payload, dict) and payload:
                store.put_raw("yahoo_chart", f"{bare_sym}|1d|{rng}", payload)
                if _resolved_ticker:
                    store.put_raw("yahoo_resolve", bare_sym, {"symbol": _resolved_ticker})

    # Extract the Yahoo chart result[0] object regardless of cache hit/miss.
    # The Yahoo API response wraps everything under {"chart": {"result": [...]}}.
    # parse_bars expects the inner result[0] dict, not the full response.
    chart_obj = payload.get("chart") if isinstance(payload, dict) else None
    result_list = chart_obj.get("result") if isinstance(chart_obj, dict) else None
    if isinstance(result_list, list) and len(result_list) > 0:
        bars = parse_bars(result_list[0])
    else:
        # Fallback: maybe payload is already the result[0] dict (older cache format)
        bars = parse_bars(payload if isinstance(payload, dict) else {})
    if not bars:
        return pd.DataFrame(columns=list(YAHOO_BAR_COLUMNS))

    records = [
        {
            "trade_date": b["date"],
            "symbol": bare_sym,
            "open": float(b["open"]),
            "high": float(b["high"]),
            "low": float(b["low"]),
            "close": float(b["close"]),
            "volume": int(b["volume"]),
        }
        for b in bars
    ]
    df = pd.DataFrame.from_records(records, columns=list(YAHOO_BAR_COLUMNS))
    _store2 = open_db_cache(resolve_db_path(Path(cache_dir), db_path))
    if _store2 is not None:
        _store2.upsert_ohlcv_daily(df, source="yahoo")
    return _filter_date_range(df, start_date, end_date)


def _parse_finmind_stock_margin_payload(
    payload: dict[str, Any], stock_id: str
) -> pd.DataFrame:
    if payload.get("status") != 200:
        raise UpstreamError(
            502,
            f"FinMind stock margin error: {payload.get('msg') or payload.get('status')}",
        )
    by_date: dict[str, tuple[float, float]] = {}
    for row in payload.get("data") or []:
        if not isinstance(row, dict):
            continue
        dt = str(row.get("date") or "").strip()
        if not _DATE_RE.fullmatch(dt):
            continue
        raw_margin = row.get("MarginPurchaseTodayBalance")
        raw_short = row.get("ShortSaleTodayBalance")
        if raw_margin is None:
            continue
        try:
            margin_val = float(raw_margin)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(margin_val) and margin_val >= 0):
            continue
        short_val = float("nan")
        if raw_short is not None:
            try:
                parsed_short = float(raw_short)
                if math.isfinite(parsed_short) and parsed_short >= 0:
                    short_val = parsed_short
            except (TypeError, ValueError):
                pass
        by_date[dt] = (margin_val, short_val)

    if not by_date:
        return pd.DataFrame(columns=list(STOCK_MARGIN_COLUMNS))
    records = [
        {
            "trade_date": dt,
            "symbol": stock_id,
            "margin_balance": by_date[dt][0],
            "short_sale_balance": by_date[dt][1],
            "data_source": "finmind",
        }
        for dt in sorted(by_date)
    ]
    return pd.DataFrame.from_records(records, columns=list(STOCK_MARGIN_COLUMNS))


def fetch_finmind_stock_margin(
    stock_id: str,
    cache_dir: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    delay_sec: float = 0.35,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_age_sec: float | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Fetch Taiwan stock margin/short-sale balances from FinMind with atomic cache."""
    bare_sym = _bare_tw_symbol(stock_id)
    cache_path = finmind_stock_margin_cache_path(Path(cache_dir), bare_sym)
    lock = _path_lock(cache_path)

    with lock:
        store = open_db_cache(resolve_db_path(Path(cache_dir), db_path))
        db_hit = store.get_raw("finmind_stock_margin", bare_sym, max_age_sec=max_age_sec) if store else None
        if isinstance(db_hit, dict) and not _parse_finmind_stock_margin_payload(db_hit, bare_sym).empty:
            payload = db_hit
        else:
            payload = _read_fresh_json(cache_path, max_age_sec=max_age_sec)
            if isinstance(payload, dict):
                if store:
                    store.put_raw("finmind_stock_margin", bare_sym, payload)
                    _pdf = _parse_finmind_stock_margin_payload(payload, bare_sym)
                    if not _pdf.empty:
                        store.upsert_stock_margin_daily(_pdf, source="finmind")
            else:
                payload = None
        if not isinstance(payload, dict):
            query_start = (
                validate_date_key(start_date)
                if start_date
                else (datetime.now(timezone.utc) - timedelta(days=1500)).strftime("%Y-%m-%d")
            )
            params = urllib.parse.urlencode(
                {
                    "dataset": "TaiwanStockMarginPurchaseShortSale",
                    "data_id": bare_sym,
                    "start_date": query_start,
                }
            )
            payload = _http_get_json_with_retry(
                f"{FINMIND_URL}?{params}",
                timeout=timeout,
                max_retries=max_retries,
                delay_sec=delay_sec,
            )
            if payload.get("status") != 200:
                raise UpstreamError(
                    502,
                    f"FinMind stock margin error: {payload.get('msg') or payload.get('status')}",
                )
            atomic_write_json(cache_path, payload)
            if store is not None:
                _ndf = _parse_finmind_stock_margin_payload(payload, bare_sym)
                if not _ndf.empty:
                    store.put_raw("finmind_stock_margin", bare_sym, payload)
                    store.upsert_stock_margin_daily(_ndf, source="finmind")

    df = _parse_finmind_stock_margin_payload(payload, bare_sym)
    return _filter_date_range(df, start_date, end_date)


def _parse_finmind_market_margin_payload(payload: dict[str, Any]) -> pd.DataFrame:
    if payload.get("status") != 200:
        raise UpstreamError(
            502,
            f"FinMind market margin error: {payload.get('msg') or payload.get('status')}",
        )
    by_date: dict[str, float] = {}
    for row in payload.get("data") or []:
        if not isinstance(row, dict):
            continue
        if row.get("name") != "MarginPurchaseMoney":
            continue
        dt = str(row.get("date") or "").strip()
        raw_val = row.get("TodayBalance")
        if not _DATE_RE.fullmatch(dt) or raw_val is None:
            continue
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num) and num > 0:
            by_date[dt] = round(num / 1e8, 4)

    if not by_date:
        return pd.DataFrame(columns=list(MARKET_MARGIN_COLUMNS))
    records = [
        {
            "trade_date": dt,
            "market_margin_balance_bn": by_date[dt],
            "data_source": "finmind",
        }
        for dt in sorted(by_date)
    ]
    return pd.DataFrame.from_records(records, columns=list(MARKET_MARGIN_COLUMNS))


def fetch_finmind_market_margin(
    cache_dir: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    delay_sec: float = 0.35,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_age_sec: float | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Fetch Taiwan market-wide margin balance (億元) from FinMind with atomic cache."""
    cache_path = finmind_market_margin_cache_path(Path(cache_dir))
    lock = _path_lock(cache_path)

    with lock:
        store = open_db_cache(resolve_db_path(Path(cache_dir), db_path))
        db_hit = store.get_raw("finmind_market_margin", "all", max_age_sec=max_age_sec) if store else None
        if isinstance(db_hit, dict) and not _parse_finmind_market_margin_payload(db_hit).empty:
            payload = db_hit
        else:
            payload = _read_fresh_json(cache_path, max_age_sec=max_age_sec)
            if isinstance(payload, dict):
                if store:
                    store.put_raw("finmind_market_margin", "all", payload)
                    _pdf = _parse_finmind_market_margin_payload(payload)
                    if not _pdf.empty:
                        store.upsert_market_margin_daily(_pdf, source="finmind")
            else:
                payload = None
        if not isinstance(payload, dict):
            query_start = (
                validate_date_key(start_date)
                if start_date
                else (datetime.now(timezone.utc) - timedelta(days=1500)).strftime("%Y-%m-%d")
            )
            params = urllib.parse.urlencode(
                {
                    "dataset": "TaiwanStockTotalMarginPurchaseShortSale",
                    "start_date": query_start,
                }
            )
            payload = _http_get_json_with_retry(
                f"{FINMIND_URL}?{params}",
                timeout=timeout,
                max_retries=max_retries,
                delay_sec=delay_sec,
            )
            if payload.get("status") != 200:
                raise UpstreamError(
                    502,
                    f"FinMind market margin error: {payload.get('msg') or payload.get('status')}",
                )
            atomic_write_json(cache_path, payload)
            if store is not None:
                _ndf = _parse_finmind_market_margin_payload(payload)
                if not _ndf.empty:
                    store.put_raw("finmind_market_margin", "all", payload)
                    store.upsert_market_margin_daily(_ndf, source="finmind")

    df = _parse_finmind_market_margin_payload(payload)
    return _filter_date_range(df, start_date, end_date)


def _extract_table_rows(payload: dict[str, Any]) -> list[Any]:
    rows: list[Any] = []
    tables = payload.get("tables")
    if isinstance(tables, list):
        for table in tables:
            if isinstance(table, dict) and isinstance(table.get("data"), list):
                rows.extend(table["data"])
    if not rows and isinstance(payload.get("aaData"), list):
        rows = list(payload["aaData"])
    if not rows and isinstance(payload.get("data"), list):
        rows = list(payload["data"])
    return rows


def _parse_exchange_margin_payload(
    payload: dict[str, Any],
    trade_date: str,
    target_symbol: str,
    *,
    market: str,
) -> dict[str, Any] | None:
    short_idx = 12 if market == "TWSE" else 14
    data_source = "twse_fallback" if market == "TWSE" else "tpex_fallback"
    for row in _extract_table_rows(payload):
        if not isinstance(row, (list, tuple)) or len(row) <= 6:
            continue
        sym_token = str(row[0] or "").strip().split()[0].upper() if str(row[0] or "").strip() else ""
        if sym_token != target_symbol:
            continue
        margin_val = _parse_number(row[6])
        if margin_val is None or margin_val < 0:
            continue
        short_val = _parse_number(row[short_idx]) if len(row) > short_idx else None
        return {
            "trade_date": trade_date,
            "symbol": target_symbol,
            "margin_balance": float(margin_val),
            "short_sale_balance": float(short_val) if short_val is not None and short_val >= 0 else float("nan"),
            "data_source": data_source,
        }
    return None


def _fetch_exchange_margin_fallback(
    symbol: str,
    market: str,
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    db_path: Path | None = None,
) -> pd.DataFrame:
    bare_sym = _bare_tw_symbol(symbol)
    norm_market = "TPEx" if market.strip().upper() == "TPEX" else "TWSE"
    records: list[dict[str, Any]] = []
    _eff_db = db_path if db_path is not None else (cfg.resolved_db_path() if hasattr(cfg, "resolved_db_path") else None)
    store = open_db_cache(resolve_db_path(Path(cfg.raw_cache_dir), _eff_db))

    for trade_date in _iter_weekdays(start_date, end_date):
        if norm_market == "TWSE":
            cache_path = twse_margin_cache_path(cfg.raw_cache_dir, trade_date)
            compact = trade_date.replace("-", "")
            params = urllib.parse.urlencode(
                {"response": "json", "date": compact, "selectType": "ALL"}
            )
            url = f"{TWSE_MARGIN_URL}?{params}"
        else:
            cache_path = tpex_margin_cache_path(cfg.raw_cache_dir, trade_date)
            roc_date = to_roc_date(trade_date)
            params = urllib.parse.urlencode(
                {"l": "zh-tw", "d": roc_date, "o": "json"}, safe="/"
            )
            url = f"{TPEX_MARGIN_URL}?{params}"

        _src = "twse_margin_day" if norm_market == "TWSE" else "tpex_margin_day"
        lock = _path_lock(cache_path)
        with lock:
            payload = store.get_raw(_src, trade_date) if store else None
            if not isinstance(payload, dict):
                payload = read_json(cache_path)
                if isinstance(payload, dict) and store:
                    store.put_raw(_src, trade_date, payload)
            if not isinstance(payload, dict):
                payload = _http_get_json_with_retry(
                    url,
                    timeout=timeout,
                    max_retries=cfg.max_retries,
                    delay_sec=cfg.request_delay_sec,
                )
                atomic_write_json(cache_path, payload)
                if store:
                    store.put_raw(_src, trade_date, payload)

        rec = _parse_exchange_margin_payload(
            payload, trade_date, bare_sym, market=norm_market
        )
        if rec is not None:
            records.append(rec)
            if store is not None:
                store.upsert_stock_margin_daily(pd.DataFrame.from_records([rec], columns=list(STOCK_MARGIN_COLUMNS)), source="exchange_fallback")

    if not records:
        return pd.DataFrame(columns=list(STOCK_MARGIN_COLUMNS))
    return pd.DataFrame.from_records(records, columns=list(STOCK_MARGIN_COLUMNS))


def fetch_margin_with_fallback(
    symbol: str,
    market: str,
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    *,
    warmup_days: int = WARMUP_CALENDAR_DAYS,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> pd.DataFrame:
    """Fetch stock margin via FinMind with 400-day warm-up, falling back to TWSE/TPEx on 429/5xx/empty (D-06)."""
    warmup_start = compute_warmup_start_date(start_date, warmup_days=warmup_days)
    try:
        df = fetch_finmind_stock_margin(
            symbol,
            cfg.raw_cache_dir,
            start_date=warmup_start,
            end_date=end_date,
            delay_sec=cfg.request_delay_sec,
            max_retries=cfg.max_retries,
            timeout=timeout,
            db_path=cfg.resolved_db_path() if hasattr(cfg, "resolved_db_path") else None,
        )
        if not df.empty:
            return df
    except UpstreamError:
        pass

    return _fetch_exchange_margin_fallback(
        symbol,
        market,
        start_date,
        end_date,
        cfg,
        timeout=timeout,
        db_path=cfg.resolved_db_path() if hasattr(cfg, "resolved_db_path") else None,
    )


def backfill_market_data(
    universe_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    *,
    max_workers: int = 4,
    warmup_days: int = WARMUP_CALENDAR_DAYS,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Path]:
    """Thread-safe, resumable full-market OHLCV + margin backfill with atomic JSON/Parquet persistence (D-06, D-10, T-01-06)."""
    validate_date_key(start_date)
    validate_date_key(end_date)
    warmup_start = compute_warmup_start_date(start_date, warmup_days=warmup_days)
    ledger = _get_shared_ledger(cfg.raw_cache_dir / "market" / "checkpoint_ledger.json")

    symbols_with_market: list[tuple[str, str]] = []
    seen: set[str] = set()
    if universe_df is not None and not universe_df.empty:
        for _, row in universe_df.iterrows():
            sym = _bare_tw_symbol(str(row["symbol"]))
            if sym in seen:
                continue
            seen.add(sym)
            mkt = str(row.get("market") or "TWSE").strip()
            symbols_with_market.append((sym, mkt))

    def _fetch_one_symbol(sym: str, mkt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        ohlcv_key = f"ohlcv:{sym}"
        try:
            ohlcv_df = fetch_yahoo_daily_bars(
                sym,
                cfg.raw_cache_dir,
                market=mkt,
                rng="5y",
                start_date=warmup_start,
                end_date=end_date,
                delay_sec=cfg.request_delay_sec,
                max_retries=cfg.max_retries,
                timeout=timeout,
                db_path=cfg.resolved_db_path() if hasattr(cfg, "resolved_db_path") else None,
            )
            ledger.mark_completed(ohlcv_key, {"rows": int(len(ohlcv_df))})
        except Exception as exc:
            ledger.mark_failed(ohlcv_key, str(exc))
            raise

        margin_key = f"margin:{sym}"
        try:
            margin_df = fetch_margin_with_fallback(
                sym,
                mkt,
                start_date,
                end_date,
                cfg,
                warmup_days=warmup_days,
                timeout=timeout,
            )
            ledger.mark_completed(margin_key, {"rows": int(len(margin_df))})
        except Exception as exc:
            ledger.mark_failed(margin_key, str(exc))
            raise

        return ohlcv_df, margin_df

    ohlcv_frames: list[pd.DataFrame] = []
    margin_frames: list[pd.DataFrame] = []

    worker_count = max(1, int(max_workers))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_map = {
            pool.submit(_fetch_one_symbol, sym, mkt): sym
            for sym, mkt in symbols_with_market
        }
        for fut in as_completed(future_map):
            ohlcv_part, margin_part = fut.result()
            if not ohlcv_part.empty:
                ohlcv_frames.append(ohlcv_part)
            if not margin_part.empty:
                margin_frames.append(margin_part)

    try:
        market_margin_df = fetch_finmind_market_margin(
            cfg.raw_cache_dir,
            start_date=warmup_start,
            end_date=end_date,
            delay_sec=cfg.request_delay_sec,
            max_retries=cfg.max_retries,
            timeout=timeout,
            db_path=cfg.resolved_db_path() if hasattr(cfg, "resolved_db_path") else None,
        )
        ledger.mark_completed("market_margin", {"rows": int(len(market_margin_df))})
    except Exception as exc:
        ledger.mark_failed("market_margin", str(exc))
        raise

    ohlcv_all = (
        pd.concat(ohlcv_frames, ignore_index=True)
        .sort_values(["symbol", "trade_date"])
        .reset_index(drop=True)
        if ohlcv_frames
        else pd.DataFrame(columns=list(YAHOO_BAR_COLUMNS))
    )
    stock_margin_all = (
        pd.concat(margin_frames, ignore_index=True)
        .sort_values(["symbol", "trade_date"])
        .reset_index(drop=True)
        if margin_frames
        else pd.DataFrame(columns=list(STOCK_MARGIN_COLUMNS))
    )

    ohlcv_path = cfg.processed_dir / "ohlcv.parquet"
    stock_margin_path = cfg.processed_dir / "stock_margin.parquet"
    market_margin_path = cfg.processed_dir / "market_margin.parquet"

    with _path_lock(ohlcv_path):
        atomic_write_parquet(ohlcv_path, ohlcv_all)
    with _path_lock(stock_margin_path):
        atomic_write_parquet(stock_margin_path, stock_margin_all)
    with _path_lock(market_margin_path):
        atomic_write_parquet(market_margin_path, market_margin_df)

    return {
        "ohlcv": ohlcv_path,
        "stock_margin": stock_margin_path,
        "market_margin": market_margin_path,
    }
