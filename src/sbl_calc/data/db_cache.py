"""Stdlib-SQLite cache store for already-fetched market data.

All SQL for the DB cache lives in this module; fetchers, inference, and the
server never write SQL. Public methods never raise sqlite errors: they log a
warning and return a safe default (None / empty frame / 0 / False / {}) so
callers degrade to the existing JSON/parquet path. Column tuples mirror the
fetcher constants (DAILY_SBL_COLUMNS in sbl_fetcher, YAHOO_BAR_COLUMNS /
STOCK_MARGIN_COLUMNS / MARKET_MARGIN_COLUMNS in market_fetcher) — keep in sync.

Raw-payload cache_key / source mapping (source -> key):
    sbl_twse_day            -> "{date}" or "{date}:{symbol}"
    sbl_twse_range          -> "range:{start}:{end}:{symbol-or-empty}"
    yahoo_chart             -> "{bare}|1d|{rng}"
    yahoo_resolve           -> "{bare}" (payload {"symbol": ticker})
    finmind_stock_margin    -> "{bare}"
    finmind_market_margin   -> "all"
    twse_margin_day         -> "{date}"
    tpex_margin_day         -> "{date}"
    server_yahoo_chart      -> "{ysym}|{interval}|{rng}" ({"result": dict})
    server_yahoo_resolve    -> "{norm_symbol}" ({"symbol": ticker})
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from sbl_calc.cache import validate_date_key, validate_symbol_key

_LOGGER = logging.getLogger(__name__)

# Mirror fetcher constants — keep in sync with sbl_fetcher/market_fetcher.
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

_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_payload_cache (
    source TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at REAL NOT NULL,
    PRIMARY KEY(source, cache_key)
);
CREATE TABLE IF NOT EXISTS sbl_daily (
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    market TEXT,
    asset_type TEXT,
    vwap_rate REAL,
    max_rate REAL,
    min_rate REAL,
    median_rate REAL,
    p75_rate REAL,
    p90_rate REAL,
    total_shares INTEGER,
    trade_count INTEGER,
    has_rate_outlier INTEGER,
    source_cache_path TEXT,
    source TEXT,
    fetched_at REAL,
    PRIMARY KEY(symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS ohlcv_daily (
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume INTEGER,
    source TEXT,
    fetched_at REAL,
    PRIMARY KEY(symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS stock_margin_daily (
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    margin_balance REAL,
    short_sale_balance REAL,
    data_source TEXT,
    source TEXT,
    fetched_at REAL,
    PRIMARY KEY(symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS market_margin_daily (
    trade_date TEXT PRIMARY KEY,
    market_margin_balance_bn REAL,
    data_source TEXT,
    source TEXT,
    fetched_at REAL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""

_SBL_NUMERIC = ("vwap_rate", "max_rate", "min_rate", "median_rate", "p75_rate", "p90_rate", "total_shares", "trade_count")
_OHLCV_NUMERIC = ("open", "high", "low", "close", "volume")
_STOCK_MARGIN_NUMERIC = ("margin_balance", "short_sale_balance")
_MARKET_MARGIN_NUMERIC = ("market_margin_balance_bn",)


def resolve_db_path(raw_cache_dir: Path, db_path: Path | None = None) -> Path:
    """Resolve DB path: explicit db_path > env SBL_CACHE_DB > raw_cache_dir/cache.db."""
    if db_path is not None:
        return Path(db_path)
    env = os.environ.get("SBL_CACHE_DB")
    if env:
        return Path(env)
    return Path(raw_cache_dir) / "cache.db"


def open_db_cache(db_path: Path | None) -> DbCache | None:
    """Return a DbCache for db_path, or None when disabled. Never raises."""
    if db_path is None:
        return None
    try:
        return DbCache(Path(db_path))
    except Exception:
        return None


class DbCache:
    """Lazy SQLite store; per-operation connections, never raises sqlite errors."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            conn.commit()
            yield conn
        finally:
            conn.close()

    def is_available(self) -> bool:
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT 1").fetchone()
                return row is not None
        except Exception as exc:
            _LOGGER.warning("DB cache unavailable at %s: %s", self._db_path, exc)
            return False

    def get_raw(self, source: str, cache_key: str, *, max_age_sec: float | None = None) -> dict | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json, fetched_at FROM raw_payload_cache WHERE source=? AND cache_key=?",
                    (source, cache_key),
                ).fetchone()
            if row is None:
                return None
            payload_json, fetched_at = row
            if max_age_sec is not None and (time.time() - float(fetched_at)) > float(max_age_sec):
                return None
            payload = json.loads(payload_json)
            if not isinstance(payload, dict):
                return None
            return payload
        except Exception as exc:
            _LOGGER.warning("DB get_raw failed (%s/%s): %s", source, cache_key, exc)
            return None

    def put_raw(self, source: str, cache_key: str, payload: dict) -> None:
        if not isinstance(payload, dict) or not payload:
            return
        try:
            text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO raw_payload_cache(source, cache_key, payload_json, fetched_at) VALUES(?,?,?,?)",
                    (source, cache_key, text, time.time()),
                )
                conn.commit()
        except Exception as exc:
            _LOGGER.warning("DB put_raw failed (%s/%s): %s", source, cache_key, exc)

    # --- normalized upserts -------------------------------------------------
    def _valid_rows(self, df: pd.DataFrame, columns: tuple[str, ...], numeric: tuple[str, ...], *, needs_symbol: bool) -> list[dict[str, Any]]:
        if df is None or len(df) == 0:
            return []
        rows: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            try:
                trade_date = validate_date_key(str(r.get("trade_date", "")).strip())
            except Exception:
                continue
            symbol: str | None = None
            if needs_symbol:
                try:
                    symbol = validate_symbol_key(str(r.get("symbol", "")).strip())
                except Exception:
                    continue
            ok = True
            for col in numeric:
                if col not in df.columns:
                    continue
                v = r.get(col)
                try:
                    fv = float(v)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    ok = False
                    break
                if not math.isfinite(fv):
                    # short_sale_balance may legitimately be NaN upstream; allow it.
                    if col == "short_sale_balance":
                        continue
                    ok = False
                    break
            if not ok:
                continue
            rec: dict[str, Any] = {}
            for col in columns:
                if col == "trade_date":
                    rec[col] = trade_date
                elif col == "symbol" and needs_symbol:
                    rec[col] = symbol
                elif col in df.columns:
                    rec[col] = r.get(col)
                else:
                    rec[col] = None
            rows.append(rec)
        return rows

    def _to_float(self, v: Any) -> float | None:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _to_int(self, v: Any) -> int | None:
        fv = self._to_float(v)
        return None if fv is None else int(round(fv))

    def upsert_sbl_daily(self, df: pd.DataFrame, *, source: str) -> int:
        try:
            rows = self._valid_rows(df, DAILY_SBL_COLUMNS, _SBL_NUMERIC, needs_symbol=True)
            if not rows:
                return 0
            now = time.time()
            params = []
            for rec in rows:
                params.append((
                    rec["symbol"], rec["trade_date"], rec.get("market"), rec.get("asset_type"),
                    self._to_float(rec.get("vwap_rate")), self._to_float(rec.get("max_rate")),
                    self._to_float(rec.get("min_rate")), self._to_float(rec.get("median_rate")),
                    self._to_float(rec.get("p75_rate")), self._to_float(rec.get("p90_rate")),
                    self._to_int(rec.get("total_shares")), self._to_int(rec.get("trade_count")),
                    1 if rec.get("has_rate_outlier") else 0,
                    None if rec.get("source_cache_path") is None else str(rec.get("source_cache_path")),
                    source, now,
                ))
            with self._lock, self._connect() as conn:
                conn.executemany(
                    """INSERT INTO sbl_daily(symbol,trade_date,market,asset_type,vwap_rate,max_rate,min_rate,median_rate,p75_rate,p90_rate,total_shares,trade_count,has_rate_outlier,source_cache_path,source,fetched_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(symbol,trade_date) DO UPDATE SET market=excluded.market,asset_type=excluded.asset_type,vwap_rate=excluded.vwap_rate,max_rate=excluded.max_rate,min_rate=excluded.min_rate,median_rate=excluded.median_rate,p75_rate=excluded.p75_rate,p90_rate=excluded.p90_rate,total_shares=excluded.total_shares,trade_count=excluded.trade_count,has_rate_outlier=excluded.has_rate_outlier,source_cache_path=excluded.source_cache_path,source=excluded.source,fetched_at=excluded.fetched_at""",
                    params,
                )
                conn.commit()
            return len(params)
        except Exception as exc:
            _LOGGER.warning("DB upsert_sbl_daily failed: %s", exc)
            return 0

    def upsert_ohlcv_daily(self, df: pd.DataFrame, *, source: str) -> int:
        try:
            rows = self._valid_rows(df, YAHOO_BAR_COLUMNS, _OHLCV_NUMERIC, needs_symbol=True)
            if not rows:
                return 0
            now = time.time()
            params = [(
                r["symbol"], r["trade_date"], self._to_float(r.get("open")), self._to_float(r.get("high")),
                self._to_float(r.get("low")), self._to_float(r.get("close")), self._to_int(r.get("volume")), source, now,
            ) for r in rows]
            with self._lock, self._connect() as conn:
                conn.executemany(
                    """INSERT INTO ohlcv_daily(symbol,trade_date,open,high,low,close,volume,source,fetched_at)
                       VALUES(?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(symbol,trade_date) DO UPDATE SET open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,volume=excluded.volume,source=excluded.source,fetched_at=excluded.fetched_at""",
                    params,
                )
                conn.commit()
            return len(params)
        except Exception as exc:
            _LOGGER.warning("DB upsert_ohlcv_daily failed: %s", exc)
            return 0

    def upsert_stock_margin_daily(self, df: pd.DataFrame, *, source: str) -> int:
        try:
            rows = self._valid_rows(df, STOCK_MARGIN_COLUMNS, _STOCK_MARGIN_NUMERIC, needs_symbol=True)
            if not rows:
                return 0
            now = time.time()
            params = [(
                r["symbol"], r["trade_date"], self._to_float(r.get("margin_balance")),
                self._to_float(r.get("short_sale_balance")),
                None if r.get("data_source") is None else str(r.get("data_source")), source, now,
            ) for r in rows]
            with self._lock, self._connect() as conn:
                conn.executemany(
                    """INSERT INTO stock_margin_daily(symbol,trade_date,margin_balance,short_sale_balance,data_source,source,fetched_at)
                       VALUES(?,?,?,?,?,?,?)
                       ON CONFLICT(symbol,trade_date) DO UPDATE SET margin_balance=excluded.margin_balance,short_sale_balance=excluded.short_sale_balance,data_source=excluded.data_source,source=excluded.source,fetched_at=excluded.fetched_at""",
                    params,
                )
                conn.commit()
            return len(params)
        except Exception as exc:
            _LOGGER.warning("DB upsert_stock_margin_daily failed: %s", exc)
            return 0

    def upsert_market_margin_daily(self, df: pd.DataFrame, *, source: str) -> int:
        try:
            rows = self._valid_rows(df, MARKET_MARGIN_COLUMNS, _MARKET_MARGIN_NUMERIC, needs_symbol=False)
            if not rows:
                return 0
            now = time.time()
            params = [(
                r["trade_date"], self._to_float(r.get("market_margin_balance_bn")),
                None if r.get("data_source") is None else str(r.get("data_source")), source, now,
            ) for r in rows]
            with self._lock, self._connect() as conn:
                conn.executemany(
                    """INSERT INTO market_margin_daily(trade_date,market_margin_balance_bn,data_source,source,fetched_at)
                       VALUES(?,?,?,?,?)
                       ON CONFLICT(trade_date) DO UPDATE SET market_margin_balance_bn=excluded.market_margin_balance_bn,data_source=excluded.data_source,source=excluded.source,fetched_at=excluded.fetched_at""",
                    params,
                )
                conn.commit()
            return len(params)
        except Exception as exc:
            _LOGGER.warning("DB upsert_market_margin_daily failed: %s", exc)
            return 0

    # --- normalized reads ---------------------------------------------------
    def _read_frame(self, sql: str, params: tuple, columns: tuple[str, ...]) -> pd.DataFrame:
        try:
            with self._connect() as conn:
                cur = conn.execute(sql, params)
                fetched = cur.fetchall()
            if not fetched:
                return pd.DataFrame(columns=list(columns))
            return pd.DataFrame.from_records([dict(zip(columns, row)) for row in fetched], columns=list(columns))
        except Exception as exc:
            _LOGGER.warning("DB read failed: %s", exc)
            return pd.DataFrame(columns=list(columns))

    def get_sbl_daily(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        sql = "SELECT trade_date,symbol,market,asset_type,vwap_rate,max_rate,min_rate,median_rate,p75_rate,p90_rate,total_shares,trade_count,has_rate_outlier,source_cache_path FROM sbl_daily WHERE symbol=?"
        params: list[Any] = [str(symbol).upper()]
        if start_date:
            sql += " AND trade_date>=?"; params.append(start_date)
        if end_date:
            sql += " AND trade_date<=?"; params.append(end_date)
        sql += " ORDER BY trade_date"
        df = self._read_frame(sql, tuple(params), DAILY_SBL_COLUMNS)
        if not df.empty and "has_rate_outlier" in df.columns:
            df["has_rate_outlier"] = df["has_rate_outlier"].fillna(0).astype(bool)
        return df

    def get_ohlcv_daily(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        sql = "SELECT trade_date,symbol,open,high,low,close,volume FROM ohlcv_daily WHERE symbol=?"
        params: list[Any] = [str(symbol).upper()]
        if start_date:
            sql += " AND trade_date>=?"; params.append(start_date)
        if end_date:
            sql += " AND trade_date<=?"; params.append(end_date)
        sql += " ORDER BY trade_date"
        return self._read_frame(sql, tuple(params), YAHOO_BAR_COLUMNS)

    def get_stock_margin_daily(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        sql = "SELECT trade_date,symbol,margin_balance,short_sale_balance,data_source FROM stock_margin_daily WHERE symbol=?"
        params: list[Any] = [str(symbol).upper()]
        if start_date:
            sql += " AND trade_date>=?"; params.append(start_date)
        if end_date:
            sql += " AND trade_date<=?"; params.append(end_date)
        sql += " ORDER BY trade_date"
        return self._read_frame(sql, tuple(params), STOCK_MARGIN_COLUMNS)

    def get_market_margin_daily(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        sql = "SELECT trade_date,market_margin_balance_bn,data_source FROM market_margin_daily WHERE 1=1"
        params: list[Any] = []
        if start_date:
            sql += " AND trade_date>=?"; params.append(start_date)
        if end_date:
            sql += " AND trade_date<=?"; params.append(end_date)
        sql += " ORDER BY trade_date"
        return self._read_frame(sql, tuple(params), MARKET_MARGIN_COLUMNS)

    def _max_date(self, sql: str, params: tuple) -> str | None:
        try:
            with self._connect() as conn:
                row = conn.execute(sql, params).fetchone()
            return str(row[0]) if row and row[0] is not None else None
        except Exception as exc:
            _LOGGER.warning("DB max date failed: %s", exc)
            return None

    def max_sbl_date(self, symbol: str) -> str | None:
        return self._max_date("SELECT MAX(trade_date) FROM sbl_daily WHERE symbol=?", (str(symbol).upper(),))

    def max_ohlcv_date(self, symbol: str) -> str | None:
        return self._max_date("SELECT MAX(trade_date) FROM ohlcv_daily WHERE symbol=?", (str(symbol).upper(),))

    def max_stock_margin_date(self, symbol: str) -> str | None:
        return self._max_date("SELECT MAX(trade_date) FROM stock_margin_daily WHERE symbol=?", (str(symbol).upper(),))

    def max_market_margin_date(self) -> str | None:
        return self._max_date("SELECT MAX(trade_date) FROM market_margin_daily", ())

    # --- meta / stats -------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return str(row[0]) if row and row[0] is not None else None
        except Exception as exc:
            _LOGGER.warning("DB get_meta failed: %s", exc)
            return None

    def set_meta(self, key: str, value: str) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, str(value)))
                conn.commit()
        except Exception as exc:
            _LOGGER.warning("DB set_meta failed: %s", exc)

    def stats(self) -> dict:
        try:
            tables: dict[str, Any] = {}
            specs = {
                "raw_payload_cache": "SELECT COUNT(*), NULL, NULL, MAX(fetched_at) FROM raw_payload_cache",
                "sbl_daily": "SELECT COUNT(*), MIN(trade_date), MAX(trade_date), MAX(fetched_at) FROM sbl_daily",
                "ohlcv_daily": "SELECT COUNT(*), MIN(trade_date), MAX(trade_date), MAX(fetched_at) FROM ohlcv_daily",
                "stock_margin_daily": "SELECT COUNT(*), MIN(trade_date), MAX(trade_date), MAX(fetched_at) FROM stock_margin_daily",
                "market_margin_daily": "SELECT COUNT(*), MIN(trade_date), MAX(trade_date), MAX(fetched_at) FROM market_margin_daily",
            }
            with self._connect() as conn:
                for name, sql in specs.items():
                    row = conn.execute(sql).fetchone()
                    tables[name] = {
                        "rows": int(row[0]) if row else 0,
                        "min_date": str(row[1]) if row and row[1] is not None else None,
                        "max_date": str(row[2]) if row and row[2] is not None else None,
                        "last_fetched_at": float(row[3]) if row and row[3] is not None else None,
                    }
            return {"db_path": str(self._db_path), "tables": tables}
        except Exception as exc:
            _LOGGER.warning("DB stats failed: %s", exc)
            return {}


def seed_from_processed_parquet(
    store: DbCache,
    paths: dict[str, Path],
    warnings: list[str] | None = None,
) -> bool:
    """Best-effort idempotent seed of normalized tables from processed parquet files."""
    try:
        if store.get_meta("parquet_seed_v1") == "done":
            return False
    except Exception:
        return False
    upserters = {
        "sbl": store.upsert_sbl_daily,
        "ohlcv": store.upsert_ohlcv_daily,
        "stock_margin": store.upsert_stock_margin_daily,
        "market_margin": store.upsert_market_margin_daily,
    }
    all_ok = True
    for key, path in paths.items():
        if key not in upserters:
            continue
        p = Path(path)
        if not p.is_file():
            continue
        try:
            df = pd.read_parquet(p)
            upserters[key](df, source="parquet_seed")
        except Exception as exc:
            all_ok = False
            if warnings is not None:
                warnings.append(f"DB parquet seed 失敗 ({key}): {exc}")
            continue
    if all_ok:
        store.set_meta("parquet_seed_v1", "done")
    return all_ok
