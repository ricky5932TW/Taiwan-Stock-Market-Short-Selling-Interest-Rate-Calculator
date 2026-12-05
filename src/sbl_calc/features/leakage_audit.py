"""Automated Zero-Leakage Auditor enforcing <= t causality and D-05 NaN target invariants (D-07, T-01-07)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sbl_calc.config import PipelineConfig
from sbl_calc.features.builder import build_symbol_features, list_feature_columns

_RAW_PERTURB_SPECS: dict[str, str] = {
    "vwap_rate": "rate",
    "max_rate": "rate_hi",
    "min_rate": "rate_lo",
    "median_rate": "rate",
    "p75_rate": "rate",
    "p90_rate": "rate_hi",
    "total_shares": "shares",
    "trade_count": "count",
    "open": "price",
    "high": "price_hi",
    "low": "price_lo",
    "close": "price",
    "volume": "volume",
    "margin_balance": "margin",
    "short_sale_balance": "margin",
    "market_margin_balance_bn": "margin",
    "market_margin": "margin",
}


@dataclass(frozen=True, slots=True)
class LeakageAuditResult:
    """Structured output returned by run_leakage_audit()."""

    passed: bool
    checked_cutoffs: list[str]
    leaking_columns: list[str]
    zero_fill_target_violations: dict[str, int]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_cutoffs": list(self.checked_cutoffs),
            "leaking_columns": list(self.leaking_columns),
            "zero_fill_target_violations": dict(self.zero_fill_target_violations),
            "details": dict(self.details),
        }


def _series_bit_equal(a: pd.Series, b: pd.Series) -> bool:
    """Return True iff two Series are bit-identical including NaN positions."""
    if len(a) != len(b):
        return False
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        arr_a = a.to_numpy(dtype=float)
        arr_b = b.to_numpy(dtype=float)
        return bool(np.array_equal(arr_a, arr_b, equal_nan=True))
    return bool(a.reset_index(drop=True).equals(b.reset_index(drop=True)))


def _perturb_future_rows(sym_df: pd.DataFrame, cutoff_idx: int) -> pd.DataFrame:
    """Heavily mutate all raw SBL, OHLCV, and margin columns strictly after cutoff_idx."""
    perturbed = sym_df.copy()
    future_mask = perturbed.index > cutoff_idx
    if not bool(future_mask.any()):
        return perturbed

    n_future = int(future_mask.sum())
    ramp = np.arange(1, n_future + 1, dtype=float)

    for col, kind in _RAW_PERTURB_SPECS.items():
        if col not in perturbed.columns:
            continue
        if kind == "rate":
            perturbed.loc[future_mask, col] = 17.5 + (ramp % 3) * 0.5
        elif kind == "rate_hi":
            perturbed.loc[future_mask, col] = 19.5 + (ramp % 2) * 0.25
        elif kind == "rate_lo":
            perturbed.loc[future_mask, col] = 0.05 + (ramp % 3) * 0.02
        elif kind == "shares":
            perturbed.loc[future_mask, col] = 50_000_000.0 + ramp * 1_000.0
        elif kind == "count":
            perturbed.loc[future_mask, col] = 99 + (ramp.astype(int) % 7)
        elif kind == "price":
            perturbed.loc[future_mask, col] = 77_777.0 + ramp * 111.0
        elif kind == "price_hi":
            perturbed.loc[future_mask, col] = 88_888.0 + ramp * 111.0
        elif kind == "price_lo":
            perturbed.loc[future_mask, col] = 66_666.0 + ramp * 111.0
        elif kind == "volume":
            perturbed.loc[future_mask, col] = 999_000_000.0 + ramp * 10_000.0
        elif kind == "margin":
            perturbed.loc[future_mask, col] = 888_888.0 + ramp * 1_234.0

    # Inject a synthetic target column to ensure feature builders strip/ignore target_* inputs.
    perturbed["target_max_rate_1"] = 19.99
    return perturbed


def _select_cutoff_indices(n_rows: int) -> list[int]:
    if n_rows < 2:
        return []
    candidates = sorted({max(0, n_rows // 3), max(0, (2 * n_rows) // 3)})
    return [idx for idx in candidates if 0 <= idx < n_rows - 1]


def run_leakage_audit(
    aligned_df: pd.DataFrame,
    feature_target_df: pd.DataFrame,
    cfg: PipelineConfig,
    sample_symbols: list[str] | None = None,
    *,
    feature_builder: Callable[[pd.DataFrame, tuple[int, ...]], pd.DataFrame] = build_symbol_features,
    max_sample_symbols: int = 5,
) -> LeakageAuditResult:
    """Verify zero future-information leakage, causal parity, and D-05 NaN target invariants.

    Checks performed:
    1. Future-perturbation invariance: mutating all raw SBL, OHLCV, and margin rows strictly
       after deterministic cutoff dates `t_cutoff` must leave all feature rows `<= t_cutoff`
       bit-identical.
    2. Pre-split global scaling / tampering check: canonical feature columns in
       `feature_target_df` must match stateless single-symbol `feature_builder` output.
    3. Target isolation check: no feature column may share a name with or retain `target_*`.
    4. Right-censored D-05 target invariant: zero rows may have `target_has_fill_H == 0`
       with a non-NaN `target_max_rate_H` or `target_vwap_rate_H`.
    """
    canonical_features = list_feature_columns(cfg.lookback_windows)
    leaking_set: set[str] = set()
    checked_cutoffs: list[str] = []
    perturbation_failures: dict[str, list[str]] = {}
    parity_mismatches: dict[str, list[str]] = {}
    target_overlap_cols: list[str] = []

    # Check 3: no feature column may share a name with target_*
    for col in canonical_features:
        if str(col).startswith("target_"):
            target_overlap_cols.append(col)
            leaking_set.add(col)

    # Determine symbols to audit deterministically
    if aligned_df is not None and not aligned_df.empty:
        has_symbol = "symbol" in aligned_df.columns
        if has_symbol:
            available_symbols = sorted(aligned_df["symbol"].dropna().astype(str).unique().tolist())
            if sample_symbols is not None:
                chosen_symbols = [s for s in sample_symbols if s in set(available_symbols)]
            else:
                chosen_symbols = available_symbols[:max_sample_symbols]
        else:
            chosen_symbols = ["__SINGLE__"]

        for sym in chosen_symbols:
            if has_symbol:
                sym_aligned = aligned_df.loc[aligned_df["symbol"].astype(str) == sym].copy()
            else:
                sym_aligned = aligned_df.copy()

            if "trade_date" in sym_aligned.columns:
                sym_aligned = sym_aligned.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
            else:
                sym_aligned = sym_aligned.reset_index(drop=True)

            n_rows = len(sym_aligned)
            if n_rows < 2:
                continue

            baseline_feat = feature_builder(sym_aligned, cfg.lookback_windows)
            raw_col_set = set(sym_aligned.columns)
            candidate_feat_cols = [
                c
                for c in baseline_feat.columns
                if c in canonical_features or (c not in raw_col_set and not str(c).startswith("target_"))
            ]

            # Check 3b: feature_builder must not retain injected target_* columns
            retained_targets = [c for c in baseline_feat.columns if str(c).startswith("target_")]
            for col in retained_targets:
                target_overlap_cols.append(col)
                leaking_set.add(col)

            # Check 1: Future-perturbation invariance across deterministic cutoffs
            for c_idx in _select_cutoff_indices(n_rows):
                cutoff_label = (
                    str(sym_aligned.loc[c_idx, "trade_date"])
                    if "trade_date" in sym_aligned.columns
                    else f"{sym}:idx={c_idx}"
                )
                if cutoff_label not in checked_cutoffs:
                    checked_cutoffs.append(cutoff_label)

                perturbed_in = _perturb_future_rows(sym_aligned, c_idx)
                perturbed_feat = feature_builder(perturbed_in, cfg.lookback_windows)

                for col in [c for c in perturbed_feat.columns if str(c).startswith("target_")]:
                    target_overlap_cols.append(col)
                    leaking_set.add(col)

                failed_cols: list[str] = []
                for col in candidate_feat_cols:
                    if col not in perturbed_feat.columns:
                        failed_cols.append(col)
                        continue
                    base_slice = baseline_feat.loc[:c_idx, col]
                    pert_slice = perturbed_feat.loc[:c_idx, col]
                    if not _series_bit_equal(base_slice, pert_slice):
                        failed_cols.append(col)

                if failed_cols:
                    perturbation_failures[f"{sym}@{cutoff_label}"] = sorted(set(failed_cols))
                    leaking_set.update(failed_cols)

            # Check 2: Compare feature_target_df against pure stateless baseline (catches global scaling/imputation)
            if feature_target_df is not None and not feature_target_df.empty:
                if has_symbol and "symbol" in feature_target_df.columns:
                    sym_ft = feature_target_df.loc[
                        feature_target_df["symbol"].astype(str) == sym
                    ].copy()
                else:
                    sym_ft = feature_target_df.copy()

                if "trade_date" in sym_ft.columns:
                    sym_ft = sym_ft.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
                else:
                    sym_ft = sym_ft.reset_index(drop=True)

                if len(sym_ft) == len(baseline_feat):
                    mismatched: list[str] = []
                    for col in canonical_features:
                        if col in sym_ft.columns and col in baseline_feat.columns:
                            if not _series_bit_equal(sym_ft[col], baseline_feat[col]):
                                mismatched.append(col)
                    if mismatched:
                        parity_mismatches[sym] = sorted(set(mismatched))
                        leaking_set.update(mismatched)

    # Check 4: D-05 zero-fill target invariant (target_has_fill_H == 0 => rate targets MUST be NaN)
    zero_fill_violations: dict[str, int] = {}
    for h in cfg.horizons:
        key = f"{h}d"
        fill_col = f"target_has_fill_{h}"
        max_col = f"target_max_rate_{h}"
        vwap_col = f"target_vwap_rate_{h}"
        if feature_target_df is None or feature_target_df.empty or fill_col not in feature_target_df.columns:
            zero_fill_violations[key] = 0
            continue

        zero_mask = pd.to_numeric(feature_target_df[fill_col], errors="coerce") == 0.0
        viol_mask = pd.Series(False, index=feature_target_df.index)
        if max_col in feature_target_df.columns:
            viol_mask |= zero_mask & pd.to_numeric(feature_target_df[max_col], errors="coerce").notna()
        if vwap_col in feature_target_df.columns:
            viol_mask |= zero_mask & pd.to_numeric(feature_target_df[vwap_col], errors="coerce").notna()
        zero_fill_violations[key] = int(viol_mask.sum())

    leaking_columns = sorted(leaking_set)
    total_target_violations = sum(zero_fill_violations.values())
    passed = (len(leaking_columns) == 0) and (total_target_violations == 0)

    details: dict[str, Any] = {
        "perturbation_failures": perturbation_failures,
        "parity_mismatches": parity_mismatches,
        "target_overlap_columns": sorted(set(target_overlap_cols)),
        "checked_horizons": list(cfg.horizons),
        "checked_lookback_windows": list(cfg.lookback_windows),
    }
    return LeakageAuditResult(
        passed=passed,
        checked_cutoffs=checked_cutoffs,
        leaking_columns=leaking_columns,
        zero_fill_target_violations=zero_fill_violations,
        details=details,
    )
