"""Strict Walk-Forward time splitting with mandatory embargo gap (D-09).

Reuses Phase 1 D-09 Walk-Forward split contract (expanding window,
embargo_days >= max_horizon) and provides the Phase 4 evaluation-facing
``split()`` convenience entry point. All folds strictly separate train,
embargo, and validation date sets with zero overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbl_calc.splits.walk_forward import (
    WalkForwardFold as _WF_Fold,
    generate_walk_forward_splits,
    load_walk_forward_splits,
    save_walk_forward_splits,
)

__all__ = [
    "WalkForwardFold",
    "split",
    "load_walk_forward_splits",
    "save_walk_forward_splits",
    "generate_walk_forward_splits",
]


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
        return {
            "fold_id": self.fold_id,
            "mode": self.mode,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "embargo_start": self.embargo_start,
            "embargo_end": self.embargo_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "embargo_days": self.embargo_days,
            "train_days": self.train_days,
            "val_days": self.val_days,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WalkForwardFold":
        return cls(**{k: payload[k] for k in cls.__dataclass_fields__})


def split(
    trading_dates: list[str],
    *,
    mode: str = "expanding",
    initial_train_days: int = 252,
    val_days: int = 60,
    step_days: int = 60,
    embargo_days: int = 20,
    max_horizon: int = 20,
    rolling_train_days: int | None = None,
) -> list[WalkForwardFold]:
    """Generate strict Walk-Forward folds with mandatory embargo gap.

    Delegates to Phase 1's ``generate_walk_forward_splits`` and re-maps each
    ``WalkForwardFold`` into this module's own dataclass so Phase 4 depends on
    a stable local contract rather than importing Phase 1 internals directly.

    Enforces D-09 / T-01-08:
    - ``embargo_days`` must be >= ``max_horizon`` (default 20 trading days).
    - Every fold strictly separates train, embargo, and val date sets with
      ``val_start_pos - train_end_pos == embargo_days + 1 > embargo_days``.
    """
    folds = generate_walk_forward_splits(
        trading_dates,
        mode=mode,
        initial_train_days=initial_train_days,
        val_days=val_days,
        step_days=step_days,
        embargo_days=embargo_days,
        max_horizon=max_horizon,
        rolling_train_days=rolling_train_days,
    )
    return [
        WalkForwardFold(
            fold_id=f.fold_id,
            mode=f.mode,
            train_start=f.train_start,
            train_end=f.train_end,
            embargo_start=f.embargo_start,
            embargo_end=f.embargo_end,
            val_start=f.val_start,
            val_end=f.val_end,
            embargo_days=f.embargo_days,
            train_days=f.train_days,
            val_days=f.val_days,
        )
        for f in folds
    ]


def __getattr__(name: str) -> Any:
    """Backward-compatible re-export of Phase 1 split helpers."""
    if name == "generate_walk_forward_splits":
        return generate_walk_forward_splits
    if name == "load_walk_forward_splits":
        return load_walk_forward_splits
    if name == "save_walk_forward_splits":
        return save_walk_forward_splits
    if name == "WalkForwardFold":
        # Return the Phase 1 fold for isinstance compatibility across modules.
        return _WF_Fold
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
