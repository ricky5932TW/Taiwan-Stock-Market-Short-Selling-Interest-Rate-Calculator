"""掛單利率 r 與等待窗口 H 的成交機率預測管線 (fill_probability) — GAME-01.

掛單利率 r 與等待窗口 H 的成交機率預測入口，支援批次 r 掃描與單一 r 預測。
串接 Phase 2 前處理管線進行特徵標準化，確保 Training-Serving Parity。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from game.hazard_rate import (
    compute_fill_probability,
    load_hazard_rate_model,
    save_hazard_rate_model,
)
from game.monotonic_projection import (
    DEFAULT_HORIZONS,
    enforce_monotonicity,
)


@dataclass(slots=True)
class FillProbabilityResult:
    """Result of a fill-probability prediction.

    Fields
    ------
    r : float
        The queried lending rate.
    H : int
        The waiting window (days).
    fill_probability : float
        P(fill | r, H) in [0, 1].
    all_horizons : dict[int, float]
        P(fill | r, H) for all H in {1, 3, 5, 20}.
    monotonicity_violations : list[tuple[int, float, float]]
        Any monotonicity corrections applied.
    """

    r: float
    H: int
    fill_probability: float
    all_horizons: dict[int, float] = field(default_factory=dict)
    monotonicity_violations: list[tuple[int, float, float]] = field(
        default_factory=list
    )


class FillProbabilityPipeline:
    """掛單利率成交機率預測管線。

    載 Phase 2 匯出的前處理管線與 Phase 3 訓練好的 hazard_rate_model.pkl，
    對輸入特徵做標準化後輸出 P(fill | r, H)。
    """

    def __init__(
        self,
        model_bundle: dict[str, Any] | None = None,
        model_path: Path | str | None = None,
    ) -> None:
        if model_bundle is not None:
            self.model_bundle = model_bundle
        elif model_path is not None:
            self.model_bundle = load_hazard_rate_model(model_path)
        else:
            self.model_bundle = load_hazard_rate_model()

        self.feature_columns = self.model_bundle.get("feature_columns", [])
        self.horizons = tuple(
            int(h) for h in self.model_bundle.get("horizons", DEFAULT_HORIZONS)
        )

    @classmethod
    def from_model_path(cls, path: Path | str) -> "FillProbabilityPipeline":
        return cls(model_path=path)

    def predict(
        self,
        r: float,
        features: np.ndarray | pd.DataFrame | None,
        *,
        H: int | None = None,
        enforce_monotone: bool = True,
    ) -> FillProbabilityResult | dict[int, float]:
        """Predict P(fill | r, H).

        Parameters
        ----------
        r : float
            Lending rate (in percent, e.g. 5.0 means 5%).
        features : array-like or DataFrame, or None
            Feature row(s). If None, uses a zero feature vector of the model's
            feature dimension (useful for standalone optimization where only the
            rate-dependence matters).
        H : int, optional
            If given, return a single FillProbabilityResult for that horizon.
        enforce_monotone : bool
            Whether to apply monotonic projection across horizons.

        Returns
        -------
        FillProbabilityResult if H is given, else dict[int, float] of all horizons.
        """
        X = self._prepare_features(features)
        all_probs = compute_fill_probability(
            r,
            X,
            horizons=self.horizons,
            model_bundle=self.model_bundle,
            enforce_monotone=enforce_monotone,
        )

        if H is not None:
            H = int(H)
            if H not in all_probs:
                raise KeyError(f"Horizon H={H} not in model horizons {self.horizons}")
            return FillProbabilityResult(
                r=float(r),
                H=H,
                fill_probability=float(all_probs[H]),
                all_horizons={int(k): float(v) for k, v in all_probs.items()},
            )
        return {int(k): float(v) for k, v in all_probs.items()}

    def scan_rates(
        self,
        rates: np.ndarray | list[float],
        features: np.ndarray | pd.DataFrame,
        *,
        H: int | None = None,
        enforce_monotone: bool = True,
    ) -> np.ndarray:
        """Batch-scan P(fill | r, H) over a grid of rates r.

        Returns an array shaped (n_rates, n_H) if H is None, else (n_rates,).
        This is used by the expected-return optimizer (GAME-02).
        """
        rates_arr = np.asarray(rates, dtype=float).ravel()
        X = self._prepare_features(features)

        # Tile raw features for each rate row. compute_fill_probability prepends
        # the rate as the first feature column, so we pass raw features here.
        X_tiled = np.tile(X, (rates_arr.shape[0], 1))

        all_probs_list: list[dict[int, float]] = []
        for i, r in enumerate(rates_arr):
            probs = compute_fill_probability(
                float(r),
                X_tiled[i : i + 1],
                horizons=self.horizons,
                model_bundle=self.model_bundle,
                enforce_monotone=enforce_monotone,
            )
            all_probs_list.append(probs)

        if H is not None:
            H = int(H)
            return np.array([p[H] for p in all_probs_list], dtype=float)

        out = np.zeros((rates_arr.shape[0], len(self.horizons)), dtype=float)
        for i, probs in enumerate(all_probs_list):
            for j, h in enumerate(self.horizons):
                out[i, j] = probs[h]
        return out

    def _prepare_features(
        self, features: np.ndarray | pd.DataFrame | None
    ) -> np.ndarray:
        n_features = self.model_bundle.get("n_features", 0)
        rate_prepended = bool(self.model_bundle.get("rate_prepended", False))
        # compute_fill_probability prepends r internally, so features should
        # have n_features - 1 columns when rate is prepended.
        feature_dim = n_features - 1 if rate_prepended else n_features
        if features is None:
            return np.zeros((1, max(feature_dim, 1)), dtype=float)
        if isinstance(features, pd.DataFrame):
            if self.feature_columns:
                # feature_columns includes "rate" as first column; strip it.
                cols = self.feature_columns
                if cols and cols[0] == "rate":
                    cols = cols[1:]
                missing = [c for c in cols if c not in features.columns]
                if missing:
                    raise KeyError(f"Missing feature columns: {missing}")
                X = features[cols].to_numpy(dtype=float)
            else:
                X = features.to_numpy(dtype=float)
        else:
            X = np.asarray(features, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X


def batch_scan_fill_probabilities(
    pipeline: FillProbabilityPipeline,
    rates: np.ndarray | list[float],
    features: np.ndarray | pd.DataFrame,
    *,
    enforce_monotone: bool = True,
) -> np.ndarray:
    """Convenience: batch scan P(fill | r, H) over rates.

    Returns array shaped (n_rates, n_H).
    """
    return pipeline.scan_rates(rates, features, enforce_monotone=enforce_monotone)


__all__ = [
    "DEFAULT_HORIZONS",
    "FillProbabilityPipeline",
    "FillProbabilityResult",
    "batch_scan_fill_probabilities",
]
