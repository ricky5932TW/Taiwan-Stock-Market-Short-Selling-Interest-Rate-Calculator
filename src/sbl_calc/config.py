"""Immutable configuration contract for the Taiwan SBL data and feature pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

LOOKBACK_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 240)
HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
EMBARGO_DAYS: int = 20
RATE_MIN_PCT: float = 0.01
RATE_MAX_PCT: float = 20.0
RATE_BOUNDS_PCT: tuple[float, float] = (RATE_MIN_PCT, RATE_MAX_PCT)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Immutable pipeline parameters enforcing D-03, D-04, D-08, D-09, and D-10."""

    lookback_windows: tuple[int, ...] = LOOKBACK_WINDOWS
    horizons: tuple[int, ...] = HORIZONS
    embargo_days: int = EMBARGO_DAYS
    rate_min_pct: float = RATE_MIN_PCT
    rate_max_pct: float = RATE_MAX_PCT
    raw_cache_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    request_delay_sec: float = 0.35
    max_retries: int = 3
    max_backoff_sec: float = 30.0
    sbl_csv_path: Path | None = None
    db_path: Path | None = None
    db_enabled: bool = True

    def __post_init__(self) -> None:
        if not self.lookback_windows or any(w <= 0 for w in self.lookback_windows):
            raise ValueError("lookback_windows must contain positive integers")
        if not self.horizons or any(h <= 0 for h in self.horizons):
            raise ValueError("horizons must contain positive integers")
        max_horizon = max(self.horizons)
        if self.embargo_days < max_horizon:
            raise ValueError(
                f"embargo_days ({self.embargo_days}) must be >= max(horizons) ({max_horizon})"
            )
        if self.rate_min_pct <= 0 or self.rate_max_pct <= self.rate_min_pct:
            raise ValueError(
                f"Invalid rate bounds: ({self.rate_min_pct}, {self.rate_max_pct})"
            )
        if self.request_delay_sec < 0:
            raise ValueError("request_delay_sec must be >= 0")
        if self.max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if self.max_backoff_sec <= 0:
            raise ValueError("max_backoff_sec must be > 0")
        object.__setattr__(self, "raw_cache_dir", Path(self.raw_cache_dir))
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))
        if self.sbl_csv_path is not None:
            object.__setattr__(self, "sbl_csv_path", Path(self.sbl_csv_path))
        if self.db_path is not None:
            object.__setattr__(self, "db_path", Path(self.db_path))

    def resolved_db_path(self) -> Path | None:
        # Precedence db_cache.resolve_db_path mirrors this for fetcher standalone calls.
        if not self.db_enabled:
            return None
        if self.db_path is not None:
            return Path(self.db_path)
        env = os.environ.get("SBL_CACHE_DB")
        if env:
            return Path(env)
        return Path(self.raw_cache_dir) / "cache.db"
