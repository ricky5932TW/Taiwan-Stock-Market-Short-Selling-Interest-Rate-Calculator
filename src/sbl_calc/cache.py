"""Atomic disk cache utilities and resumable checkpoint ledger (D-10, T-01-01)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SYMBOL_KEY_RE = re.compile(r"^[A-Z0-9._-]+$")
DATE_KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATE_KEY_RE_ALT = re.compile(r"^\d{4}/\d{2}/\d{2}$")


def validate_symbol_key(symbol: str) -> str:
    """Validate and normalize a symbol cache key, rejecting path traversal."""
    cleaned = symbol.strip().upper()
    if not cleaned or ".." in cleaned or not SYMBOL_KEY_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid symbol cache key: {symbol!r}")
    return cleaned


def validate_date_key(date_str: str) -> str:
    """Validate a YYYY-MM-DD or YYYY/MM/DD date cache key."""
    cleaned = date_str.strip()
    if DATE_KEY_RE.fullmatch(cleaned):
        datetime.strptime(cleaned, "%Y-%m-%d")
        return cleaned
    if DATE_KEY_RE_ALT.fullmatch(cleaned):
        # Convert YYYY/MM/DD to YYYY-MM-DD for internal consistency
        return cleaned.replace("/", "-")
    raise ValueError(f"Invalid date cache key: {date_str!r}")


def _normalize_resolved_path(path: Path) -> Path:
    resolved = str(Path(path).resolve())
    if resolved.startswith("\\\\?\\UNC\\"):
        resolved = "\\\\" + resolved[8:]
    elif resolved.startswith("\\\\?\\"):
        resolved = resolved[4:]
    return Path(resolved)


def safe_cache_path(base_dir: Path, *parts: str) -> Path:
    """Resolve a cache path strictly beneath base_dir, preventing traversal."""
    root = _normalize_resolved_path(Path(base_dir))
    target = _normalize_resolved_path(root.joinpath(*parts))
    if target != root and root not in target.parents:
        raise ValueError(f"Cache path escapes base directory: {target}")
    return target


def _sibling_tmp_path(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def _atomic_replace(src: Path, dst: Path, retries: int = 10) -> None:
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(0.01 * (attempt + 1))


def atomic_write_json(path: Path, payload: object) -> Path:
    """Atomically write JSON via a sibling .tmp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _sibling_tmp_path(target)
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        _atomic_replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_json(path: Path) -> object | None:
    """Read a JSON file if it exists, returning None when absent."""
    target = Path(path)
    if not target.exists():
        return None
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_parquet(path: Path, df: pd.DataFrame) -> Path:
    """Atomically write a DataFrame to Parquet via sibling .tmp + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _sibling_tmp_path(target)
    try:
        df.to_parquet(tmp_path, engine="pyarrow", index=False)
        _atomic_replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


class CacheCheckpointLedger:
    """Atomic JSON checkpoint ledger for resumable, concurrent-safe ingestion."""

    def __init__(self, ledger_path: Path) -> None:
        self.ledger_path = Path(ledger_path)
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            raw = read_json(self.ledger_path)
            if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                self._entries = {str(k): dict(v) for k, v in raw["entries"].items() if isinstance(v, dict)}
            else:
                self._entries = {}
            return dict(self._entries)

    def _flush_locked(self) -> None:
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "entries": self._entries,
        }
        atomic_write_json(self.ledger_path, payload)

    def is_completed(self, key: str) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            return bool(entry and entry.get("status") == "completed")

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entries.get(key)
            return dict(entry) if entry is not None else None

    def mark_completed(self, key: str, metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            record: dict[str, Any] = {
                "status": "completed",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if metadata:
                record.update(metadata)
            self._entries[key] = record
            self._flush_locked()

    def mark_failed(self, key: str, error: str) -> None:
        with self._lock:
            self._entries[key] = {
                "status": "failed",
                "error": error,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._flush_locked()

    def completed_keys(self) -> set[str]:
        with self._lock:
            return {k for k, v in self._entries.items() if v.get("status") == "completed"}

    def summary(self) -> dict[str, int]:
        with self._lock:
            completed = sum(1 for v in self._entries.values() if v.get("status") == "completed")
            failed = sum(1 for v in self._entries.values() if v.get("status") == "failed")
            return {"total": len(self._entries), "completed": completed, "failed": failed}
