"""Deterministic Expanding/Rolling Walk-Forward splitter with mandatory embargo gap (D-09, T-01-08)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sbl_calc.cache import atomic_write_json, read_json, validate_date_key
from sbl_calc.config import EMBARGO_DAYS, HORIZONS

VALID_SPLIT_MODES: frozenset[str] = frozenset({"expanding", "rolling"})


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Immutable chronological Walk-Forward fold with explicit embargo boundaries."""

    fold_id: int
    mode: str
    train_start: str
    train_end: str
    embargo_start: str
    embargo_end: str
    val_start: str
    val_end: str
    embargo_days: int
    train_days: int
    val_days: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WalkForwardFold:
        return cls(
            fold_id=int(payload["fold_id"]),
            mode=str(payload["mode"]),
            train_start=validate_date_key(str(payload["train_start"])),
            train_end=validate_date_key(str(payload["train_end"])),
            embargo_start=validate_date_key(str(payload["embargo_start"])),
            embargo_end=validate_date_key(str(payload["embargo_end"])),
            val_start=validate_date_key(str(payload["val_start"])),
            val_end=validate_date_key(str(payload["val_end"])),
            embargo_days=int(payload["embargo_days"]),
            train_days=int(payload["train_days"]),
            val_days=int(payload["val_days"]),
        )


def generate_walk_forward_splits(
    trading_dates: Sequence[str],
    *,
    mode: str = "expanding",
    initial_train_days: int = 252,
    val_days: int = 60,
    step_days: int = 60,
    embargo_days: int = EMBARGO_DAYS,
    max_horizon: int = max(HORIZONS),
    rolling_train_days: int | None = None,
    min_date: str | None = None,
) -> list[WalkForwardFold]:
    """Generate deterministic chronological Walk-Forward folds with mandatory purge/embargo gap.

    Enforces D-09 and T-01-08:
    - `embargo_days` must be >= `max_horizon` (default 20 trading days).
    - Every fold strictly separates `train`, `embargo`, and `val` date sets with
      `val_start_pos - train_end_pos == embargo_days + 1 > embargo_days`.
    - When `min_date` is supplied, dates earlier than `min_date` (e.g., OHLCV warmup
      dates prior to SBL coverage) are excluded before constructing folds.
    """
    if mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Unsupported split mode: {mode!r}; expected one of {sorted(VALID_SPLIT_MODES)}")
    if max_horizon <= 0:
        raise ValueError("max_horizon must be a positive integer")
    if embargo_days < max_horizon:
        raise ValueError(
            f"embargo_days ({embargo_days}) must be >= max_horizon ({max_horizon})"
        )
    if initial_train_days <= 0:
        raise ValueError("initial_train_days must be a positive integer")
    if val_days <= 0:
        raise ValueError("val_days must be a positive integer")
    if step_days <= 0:
        raise ValueError("step_days must be a positive integer")

    if mode == "rolling":
        effective_rolling = initial_train_days if rolling_train_days is None else rolling_train_days
        if effective_rolling <= 0:
            raise ValueError("rolling_train_days must be a positive integer")
    else:
        effective_rolling = None

    unique_dates = sorted({validate_date_key(str(d)[:10]) for d in trading_dates})
    if min_date is not None:
        min_date_key = validate_date_key(str(min_date)[:10])
        unique_dates = [d for d in unique_dates if d >= min_date_key]
    n_dates = len(unique_dates)

    folds: list[WalkForwardFold] = []
    first_train_len = effective_rolling if (mode == "rolling" and effective_rolling is not None) else initial_train_days
    train_end_pos = first_train_len - 1
    fold_id = 0

    while True:
        embargo_start_pos = train_end_pos + 1
        embargo_end_pos = train_end_pos + embargo_days
        val_start_pos = embargo_end_pos + 1
        val_end_pos = val_start_pos + val_days - 1

        if val_end_pos >= n_dates:
            break

        if mode == "expanding":
            train_start_pos = 0
        else:
            assert effective_rolling is not None
            train_start_pos = max(0, train_end_pos - effective_rolling + 1)

        # Defensive invariant checks (T-01-08): zero overlap & strict embargo gap
        if not (train_start_pos <= train_end_pos < embargo_start_pos <= embargo_end_pos < val_start_pos <= val_end_pos):
            raise ValueError("Invalid Walk-Forward fold index ordering")
        if (val_start_pos - train_end_pos) <= embargo_days:
            raise ValueError("Embargo gap invariant violated")

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                mode=mode,
                train_start=unique_dates[train_start_pos],
                train_end=unique_dates[train_end_pos],
                embargo_start=unique_dates[embargo_start_pos],
                embargo_end=unique_dates[embargo_end_pos],
                val_start=unique_dates[val_start_pos],
                val_end=unique_dates[val_end_pos],
                embargo_days=embargo_days,
                train_days=train_end_pos - train_start_pos + 1,
                val_days=val_end_pos - val_start_pos + 1,
            )
        )
        fold_id += 1
        train_end_pos += step_days

    return folds


def save_walk_forward_splits(
    folds: Sequence[WalkForwardFold],
    path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist Walk-Forward fold definitions atomically as JSON for Phases 2-4."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fold_count": len(folds),
        "mode": folds[0].mode if folds else None,
        "embargo_days": folds[0].embargo_days if folds else None,
        "metadata": dict(metadata) if metadata else {},
        "folds": [f.to_dict() for f in folds],
    }
    return atomic_write_json(Path(path), payload)


def load_walk_forward_splits(path: Path) -> list[WalkForwardFold]:
    """Load persisted Walk-Forward fold definitions from JSON."""
    raw = read_json(Path(path))
    if not isinstance(raw, dict) or not isinstance(raw.get("folds"), list):
        raise ValueError(f"Invalid Walk-Forward splits file: {path}")
    return [WalkForwardFold.from_dict(item) for item in raw["folds"]]
