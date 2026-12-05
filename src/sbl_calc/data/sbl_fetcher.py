"""TWSE and TPEx public SBL daily transaction fetchers, resumable backfill, and daily rate aggregator (D-01, D-02, D-03, D-10)."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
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
from sbl_calc.config import RATE_MAX_PCT, RATE_MIN_PCT, PipelineConfig

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TWSE_SBL_URL = "https://www.twse.com.tw/rwd/zh/lending/t13sa710"
TPEX_SBL_URL = "https://www.tpex.org.tw/www/zh-tw/sbl/sblTrans"
DEFAULT_TIMEOUT_SEC = 15.0
SHARES_PER_LOT = 1000

RAW_SBL_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "market",
    "asset_type",
    "rate_pct",
    "shares",
    "rate_outlier_flag",
    "source_cache_path",
)

DAILY_SBL_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "market",
    "asset_type",
    "vwap_rate",
    "max_rate",
    "min_rate",
    "median_rate",
    "p75_rate",
    "p90_rate",
    "total_shares",
    "trade_count",
    "has_rate_outlier",
    "source_cache_path",
)

_ROC_DATE_RE = re.compile(r"^(\d{2,3})年(\d{1,2})月(\d{1,2})日$")
_ROC_SLASH_RE = re.compile(r"^(\d{2,3})/(\d{1,2})/(\d{1,2})$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class UpstreamError(Exception):
    """Raised when an upstream public data endpoint fails or returns invalid data."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def classify_asset_type(symbol: str) -> str:
    """Classify Taiwan security code as ETF (00-prefixed) or stock (D-01)."""
    cleaned = str(symbol or "").strip().upper()
    return "ETF" if cleaned.startswith("00") else "stock"


def _infer_asset_type(symbol: str) -> str:
    return classify_asset_type(symbol)


def to_roc_date(trade_date: str) -> str:
    """Convert YYYY-MM-DD Gregorian date string to ROC YYY/MM/DD format."""
    norm = validate_date_key(trade_date)
    year_s, month_s, day_s = norm.split("-")
    roc_year = int(year_s) - 1911
    if roc_year <= 0:
        raise ValueError(f"Date predates ROC calendar: {trade_date!r}")
    return f"{roc_year:03d}/{month_s}/{day_s}"


def _parse_roc_or_iso_date(raw: Any, fallback_date: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return fallback_date
    if _ISO_DATE_RE.fullmatch(text):
        return text
    m = _ROC_DATE_RE.fullmatch(text) or _ROC_SLASH_RE.fullmatch(text)
    if m:
        year = int(m.group(1)) + 1911
        month = int(m.group(2))
        day = int(m.group(3))
        return f"{year:04d}-{month:02d}-{day:02d}"
    return fallback_date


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


def _http_get_json_with_retry(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_retries: int = 3,
    delay_sec: float = 0.35,
) -> dict[str, Any]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, */*",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        if delay_sec > 0:
            time.sleep(delay_sec if attempt == 0 else delay_sec * (2**attempt))
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_text)
            if not isinstance(payload, dict):
                raise UpstreamError(502, f"Unexpected non-object JSON from {url}")
            return payload
        except urllib.error.HTTPError as exc:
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


def _parse_sbl_rows(
    rows_raw: list[Any],
    *,
    trade_date: str,
    market: str,
    source_cache_path: str,
    stock_no: str | None = None,
    rate_min_pct: float = RATE_MIN_PCT,
    rate_max_pct: float = RATE_MAX_PCT,
) -> pd.DataFrame:
    norm_date = validate_date_key(trade_date)
    target_symbol = validate_symbol_key(stock_no) if stock_no else None
    records: list[dict[str, Any]] = []

    for row in rows_raw:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        row_date = _parse_roc_or_iso_date(row[0], norm_date)
        sym_field = str(row[1] or "").strip()
        if not sym_field:
            continue
        symbol_token = sym_field.split()[0].strip().upper()
        try:
            symbol = validate_symbol_key(symbol_token)
        except ValueError:
            continue
        if target_symbol and symbol != target_symbol:
            continue

        lots = _parse_number(row[3])
        rate_pct = _parse_number(row[4])
        if lots is None or lots <= 0 or rate_pct is None:
            continue
        shares = int(round(lots * SHARES_PER_LOT))
        if shares <= 0:
            continue

        outlier = bool(rate_pct < rate_min_pct or rate_pct > rate_max_pct)
        records.append(
            {
                "trade_date": row_date,
                "symbol": symbol,
                "market": market,
                "asset_type": classify_asset_type(symbol),
                "rate_pct": float(rate_pct),
                "shares": shares,
                "rate_outlier_flag": outlier,
                "source_cache_path": source_cache_path,
            }
        )

    if not records:
        return pd.DataFrame(columns=list(RAW_SBL_COLUMNS))
    return pd.DataFrame.from_records(records, columns=list(RAW_SBL_COLUMNS))


def parse_twse_sbl_payload(
    payload: dict[str, Any],
    trade_date: str,
    source_cache_path: str,
    *,
    stock_no: str | None = None,
    rate_min_pct: float = RATE_MIN_PCT,
    rate_max_pct: float = RATE_MAX_PCT,
) -> pd.DataFrame:
    """Parse raw TWSE t13sa710 JSON payload into canonical SBL transaction rows."""
    rows_raw = payload.get("data") or []
    if not isinstance(rows_raw, list):
        rows_raw = []
    return _parse_sbl_rows(
        rows_raw,
        trade_date=trade_date,
        market="TWSE",
        source_cache_path=source_cache_path,
        stock_no=stock_no,
        rate_min_pct=rate_min_pct,
        rate_max_pct=rate_max_pct,
    )


parse_sbl_twse_payload = parse_twse_sbl_payload


def parse_tpex_sbl_payload(
    payload: dict[str, Any],
    trade_date: str,
    source_cache_path: str,
    *,
    stock_no: str | None = None,
    rate_min_pct: float = RATE_MIN_PCT,
    rate_max_pct: float = RATE_MAX_PCT,
) -> pd.DataFrame:
    """Parse raw TPEx SBL JSON payload into canonical SBL transaction rows."""
    rows_raw: list[Any] = []
    tables = payload.get("tables")
    if isinstance(tables, list):
        for table in tables:
            if isinstance(table, dict) and isinstance(table.get("data"), list):
                rows_raw.extend(table["data"])
    if not rows_raw and isinstance(payload.get("aaData"), list):
        rows_raw = list(payload["aaData"])
    if not rows_raw and isinstance(payload.get("data"), list):
        rows_raw = list(payload["data"])

    return _parse_sbl_rows(
        rows_raw,
        trade_date=trade_date,
        market="TPEx",
        source_cache_path=source_cache_path,
        stock_no=stock_no,
        rate_min_pct=rate_min_pct,
        rate_max_pct=rate_max_pct,
    )


def sbl_twse_cache_path(cache_dir: Path, trade_date: str, stock_no: str | None = None) -> Path:
    """Return validated atomic cache path for a TWSE SBL daily JSON payload."""
    norm_date = validate_date_key(trade_date)
    if stock_no:
        norm_sym = validate_symbol_key(stock_no)
        return safe_cache_path(cache_dir, "sbl", "twse", f"{norm_date}_{norm_sym}.json")
    return safe_cache_path(cache_dir, "sbl", "twse", f"{norm_date}.json")


def sbl_tpex_cache_path(cache_dir: Path, trade_date: str, stock_no: str | None = None) -> Path:
    """Return validated atomic cache path for a TPEx SBL daily JSON payload."""
    norm_date = validate_date_key(trade_date)
    if stock_no:
        norm_sym = validate_symbol_key(stock_no)
        return safe_cache_path(cache_dir, "sbl", "tpex", f"{norm_date}_{norm_sym}.json")
    return safe_cache_path(cache_dir, "sbl", "tpex", f"{norm_date}.json")


def fetch_sbl_day_twse(
    trade_date: str,
    cache_dir: Path,
    delay_sec: float = 0.35,
    *,
    stock_no: str | None = None,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    rate_min_pct: float = RATE_MIN_PCT,
    rate_max_pct: float = RATE_MAX_PCT,
) -> pd.DataFrame:
    """Fetch one day of TWSE public SBL transactions with disk-first atomic caching."""
    norm_date = validate_date_key(trade_date)
    norm_sym = validate_symbol_key(stock_no) if stock_no else None
    cache_path = sbl_twse_cache_path(Path(cache_dir), norm_date, norm_sym)

    payload = read_json(cache_path)
    if not isinstance(payload, dict):
        compact = norm_date.replace("-", "")
        params: dict[str, str] = {
            "response": "json",
            "startDate": compact,
            "endDate": compact,
        }
        if norm_sym:
            params["stockNo"] = norm_sym
        url = f"{TWSE_SBL_URL}?{urllib.parse.urlencode(params)}"
        payload = _http_get_json_with_retry(
            url,
            timeout=timeout,
            max_retries=max_retries,
            delay_sec=delay_sec,
        )
        atomic_write_json(cache_path, payload)

    return parse_twse_sbl_payload(
        payload,
        norm_date,
        str(cache_path),
        stock_no=norm_sym,
        rate_min_pct=rate_min_pct,
        rate_max_pct=rate_max_pct,
    )


def fetch_sbl_day_tpex(
    trade_date: str,
    cache_dir: Path,
    delay_sec: float = 0.35,
    *,
    stock_no: str | None = None,
    max_retries: int = 3,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    rate_min_pct: float = RATE_MIN_PCT,
    rate_max_pct: float = RATE_MAX_PCT,
) -> pd.DataFrame:
    """Fetch one day of TPEx public SBL transactions with ROC date conversion and atomic caching."""
    norm_date = validate_date_key(trade_date)
    norm_sym = validate_symbol_key(stock_no) if stock_no else None
    cache_path = sbl_tpex_cache_path(Path(cache_dir), norm_date, norm_sym)

    payload = read_json(cache_path)
    if not isinstance(payload, dict):
        roc_date = to_roc_date(norm_date)
        params: dict[str, str] = {
            "l": "zh-tw",
            "d": roc_date,
            "o": "json",
        }
        if norm_sym:
            params["stkno"] = norm_sym
        url = f"{TPEX_SBL_URL}?{urllib.parse.urlencode(params, safe='/')}"
        payload = _http_get_json_with_retry(
            url,
            timeout=timeout,
            max_retries=max_retries,
            delay_sec=delay_sec,
        )
        atomic_write_json(cache_path, payload)

    return parse_tpex_sbl_payload(
        payload,
        norm_date,
        str(cache_path),
        stock_no=norm_sym,
        rate_min_pct=rate_min_pct,
        rate_max_pct=rate_max_pct,
    )


def aggregate_sbl_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate intraday SBL transactions into daily distribution metrics (D-02)."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=list(DAILY_SBL_COLUMNS))

    df = raw_df.copy()
    df["rate_pct"] = pd.to_numeric(df["rate_pct"], errors="coerce")
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce")
    df = df.dropna(subset=["trade_date", "symbol", "rate_pct", "shares"])
    df = df[df["shares"] > 0]
    if df.empty:
        return pd.DataFrame(columns=list(DAILY_SBL_COLUMNS))

    if "rate_outlier_flag" not in df.columns:
        df["rate_outlier_flag"] = (df["rate_pct"] < RATE_MIN_PCT) | (
            df["rate_pct"] > RATE_MAX_PCT
        )

    records: list[dict[str, Any]] = []
    grouped = df.groupby(["trade_date", "symbol"], sort=True)
    for (trade_date, symbol), grp in grouped:
        rates = grp["rate_pct"].to_numpy(dtype=float)
        shares = grp["shares"].to_numpy(dtype=float)
        total_shares = int(round(float(shares.sum())))
        vwap_rate = float(np.average(rates, weights=shares))
        source_path = ""
        if "source_cache_path" in grp.columns:
            non_empty = [str(p).strip() for p in grp["source_cache_path"].dropna() if str(p).strip()]
            if non_empty:
                source_path = non_empty[0]
        records.append(
            {
                "trade_date": str(trade_date),
                "symbol": str(symbol),
                "market": str(grp["market"].iloc[0]) if "market" in grp.columns else "TWSE",
                "asset_type": (
                    str(grp["asset_type"].iloc[0])
                    if "asset_type" in grp.columns
                    else classify_asset_type(str(symbol))
                ),
                "vwap_rate": vwap_rate,
                "max_rate": float(np.max(rates)),
                "min_rate": float(np.min(rates)),
                "median_rate": float(np.median(rates)),
                "p75_rate": float(np.percentile(rates, 75)),
                "p90_rate": float(np.percentile(rates, 90)),
                "total_shares": total_shares,
                "trade_count": int(len(rates)),
                "has_rate_outlier": bool(grp["rate_outlier_flag"].astype(bool).any()),
                "source_cache_path": source_path,
            }
        )

    return pd.DataFrame.from_records(records, columns=list(DAILY_SBL_COLUMNS))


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


def backfill_sbl_range(
    start_date: str,
    end_date: str,
    cfg: PipelineConfig,
    *,
    markets: tuple[str, ...] = ("TWSE", "TPEx"),
    output_filename: str = "sbl_daily.parquet",
) -> pd.DataFrame:
    """Resumable full-market TWSE + TPEx SBL backfill with checkpoint ledger and atomic Parquet output."""
    trade_dates = _iter_weekdays(start_date, end_date)
    ledger = CacheCheckpointLedger(cfg.raw_cache_dir / "sbl" / "checkpoint_ledger.json")
    frames: list[pd.DataFrame] = []

    for trade_date in trade_dates:
        for market in markets:
            if market == "TWSE":
                cache_path = sbl_twse_cache_path(cfg.raw_cache_dir, trade_date)
                key = f"TWSE:{trade_date}"
                if ledger.is_completed(key):
                    cached = read_json(cache_path)
                    if isinstance(cached, dict):
                        df_part = parse_twse_sbl_payload(
                            cached,
                            trade_date,
                            str(cache_path),
                            rate_min_pct=cfg.rate_min_pct,
                            rate_max_pct=cfg.rate_max_pct,
                        )
                        if not df_part.empty:
                            frames.append(df_part)
                    continue
                try:
                    df_part = fetch_sbl_day_twse(
                        trade_date,
                        cfg.raw_cache_dir,
                        delay_sec=cfg.request_delay_sec,
                        max_retries=cfg.max_retries,
                        rate_min_pct=cfg.rate_min_pct,
                        rate_max_pct=cfg.rate_max_pct,
                    )
                except Exception as exc:
                    ledger.mark_failed(key, str(exc))
                    raise
                ledger.mark_completed(
                    key,
                    {"cache_path": str(cache_path), "rows": int(len(df_part))},
                )
                if not df_part.empty:
                    frames.append(df_part)
            elif market == "TPEx":
                cache_path = sbl_tpex_cache_path(cfg.raw_cache_dir, trade_date)
                key = f"TPEx:{trade_date}"
                if ledger.is_completed(key):
                    cached = read_json(cache_path)
                    if isinstance(cached, dict):
                        df_part = parse_tpex_sbl_payload(
                            cached,
                            trade_date,
                            str(cache_path),
                            rate_min_pct=cfg.rate_min_pct,
                            rate_max_pct=cfg.rate_max_pct,
                        )
                        if not df_part.empty:
                            frames.append(df_part)
                    continue
                try:
                    df_part = fetch_sbl_day_tpex(
                        trade_date,
                        cfg.raw_cache_dir,
                        delay_sec=cfg.request_delay_sec,
                        max_retries=cfg.max_retries,
                        rate_min_pct=cfg.rate_min_pct,
                        rate_max_pct=cfg.rate_max_pct,
                    )
                except Exception as exc:
                    ledger.mark_failed(key, str(exc))
                    raise
                ledger.mark_completed(
                    key,
                    {"cache_path": str(cache_path), "rows": int(len(df_part))},
                )
                if not df_part.empty:
                    frames.append(df_part)
            else:
                raise ValueError(f"Unsupported market: {market!r}")

    combined_raw = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(RAW_SBL_COLUMNS))
    )
    daily_df = aggregate_sbl_daily(combined_raw)
    atomic_write_parquet(cfg.processed_dir / output_filename, daily_df)
    return daily_df
