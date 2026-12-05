"""Free market OHLCV (Yahoo Finance) and margin balance (FinMind) fetchers with atomic disk cache (D-06, T-01-02)."""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sbl_calc.cache import (
    atomic_write_json,
    read_json,
    safe_cache_path,
    validate_date_key,
    validate_symbol_key,
)
from sbl_calc.data.sbl_fetcher import DEFAULT_TIMEOUT_SEC, USER_AGENT, UpstreamError

YAHOO_HOSTS: tuple[str, ...] = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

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
)
MARKET_MARGIN_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "market_margin_balance_bn",
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_resolved_yahoo: dict[str, str] = {}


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


def to_yahoo(symbol: str) -> str:
    """Convert a Taiwan or display symbol to its default Yahoo Finance ticker."""
    s = _normalize_raw_symbol(symbol)
    if s in SYMBOL_MAP:
        return SYMBOL_MAP[s]
    if re.fullmatch(r"\d{4,6}[A-Z]?", s):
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
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 3,
    delay_sec: float = 0.35,
) -> str:
    """Resolve a Taiwan symbol to a live Yahoo ticker (.TW -> .TWO)."""
    norm = _normalize_raw_symbol(symbol)
    if norm in SYMBOL_MAP:
        return SYMBOL_MAP[norm]
    if re.fullmatch(r"\d{4,6}[A-Z]?", norm):
        cache_key = norm
        candidates = [f"{norm}.TW", f"{norm}.TWO"]
    elif norm.endswith(".TW"):
        cache_key = norm
        candidates = [norm, norm[:-3] + ".TWO"]
    else:
        return norm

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


def fetch_yahoo_daily_bars(
    symbol: str,
    cache_dir: Path,
    *,
    rng: str = "5y",
    start_date: str | None = None,
    end_date: str | None = None,
    delay_sec: float = 0.35,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars from Yahoo Finance with disk-first atomic cache."""
    bare_sym = _bare_tw_symbol(symbol)
    cache_path = yahoo_chart_cache_path(Path(cache_dir), bare_sym, interval="1d", rng=rng)
    payload = read_json(cache_path)

    if not isinstance(payload, dict):
        ysym = resolve_yahoo(
            symbol, timeout=timeout, max_retries=max_retries, delay_sec=delay_sec
        )
        payload = fetch_yahoo_chart(
            ysym,
            "1d",
            rng,
            timeout=timeout,
            max_retries=max_retries,
            delay_sec=delay_sec,
        )
        atomic_write_json(cache_path, payload)

    bars = parse_bars(payload)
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
) -> pd.DataFrame:
    """Fetch Taiwan stock margin/short-sale balances from FinMind with atomic cache."""
    bare_sym = _bare_tw_symbol(stock_id)
    cache_path = finmind_stock_margin_cache_path(Path(cache_dir), bare_sym)
    payload = read_json(cache_path)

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
        {"trade_date": dt, "market_margin_balance_bn": by_date[dt]}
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
) -> pd.DataFrame:
    """Fetch Taiwan market-wide margin balance (億元) from FinMind with atomic cache."""
    cache_path = finmind_market_margin_cache_path(Path(cache_dir))
    payload = read_json(cache_path)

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

    df = _parse_finmind_market_margin_payload(payload)
    return _filter_date_range(df, start_date, end_date)
