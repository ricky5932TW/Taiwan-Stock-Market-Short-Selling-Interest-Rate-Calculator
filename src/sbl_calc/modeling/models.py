"""Model factory & feature-compression wrappers for Phase 2 (MODL-01, MODL-02).

All models are deterministic given ``random_state`` and expose a scikit-learn
``fit`` / ``predict`` surface so they compose with the experiment runner and are
serialisable via joblib for Phase 5 inference (MODL-04).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 20250101

# Registry of base regressors keyed by a stable name (MODL-01).
BASE_MODELS: dict[str, str] = {
    "linear": "linear",
    "knn": "knn",
    "mlp": "mlp",
}


def _make_base_estimator(name: str) -> BaseEstimator:
    """Return a fresh, deterministic base regressor for ``name``."""
    key = name.strip().lower()
    if key == "linear":
        return LinearRegression()
    if key == "knn":
        return KNeighborsRegressor(n_neighbors=15, weights="distance", p=2)
    if key == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=1e-2,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.1,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown base model: {name!r}; expected one of {sorted(BASE_MODELS)}")


class CompressedRegressor(BaseEstimator, RegressorMixin):
    """Wrap a base regressor with optional feature compression (MODL-02).

    ``method`` is one of ``"none"`` (no compression), ``"pca"`` or ``"pls"``.
    Compression is fit on the training fold only (no leakage). ``n_components`` may be
    an int or a float in ``(0, 1)`` for PCA variance ratio.
    A StandardScaler is always fit first so MLP/KNN/PLS receive standardized inputs,
    enabling fair ablation and preventing divergence.
    """

    def __init__(
        self,
        base_model: str = "linear",
        method: str = "none",
        n_components: float | int | None = None,
    ) -> None:
        self.base_model = base_model
        self.method = method
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CompressedRegressor":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        method = str(self.method).strip().lower()
        self.method_ = method
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X_arr)
        self.reducer_: Any | None = None
        self.estimator_: BaseEstimator = _make_base_estimator(self.base_model)

        if method == "none":
            Xt = Xs
        elif method == "pca":
            n = self.n_components if self.n_components is not None else min(10, Xs.shape[1])
            self.reducer_ = PCA(n_components=n, random_state=RANDOM_STATE)
            Xt = self.reducer_.fit_transform(Xs)
        elif method == "pls":
            n = int(self.n_components) if self.n_components is not None else min(5, Xs.shape[1])
            self.reducer_ = PLSRegression(n_components=max(1, n), scale=True)
            xt_out = self.reducer_.fit_transform(Xs, y_arr)
            Xt = xt_out[0] if isinstance(xt_out, tuple) else xt_out
            if Xt.ndim == 1:
                Xt = Xt.reshape(-1, 1)
        else:
            raise ValueError(f"Unknown compression method: {self.method!r}")

        self.estimator_.fit(Xt, y_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        Xs = self.scaler_.transform(X_arr)
        if self.reducer_ is None:
            Xt = Xs
        elif self.method_ == "pls":
            xt_out = self.reducer_.transform(Xs)
            Xt = xt_out[0] if isinstance(xt_out, tuple) else xt_out
            if Xt.ndim == 1:
                Xt = Xt.reshape(-1, 1)
        else:
            Xt = self.reducer_.transform(Xs)
        return np.asarray(self.estimator_.predict(Xt), dtype=float)


def build_model(
    base_model: str = "linear",
    method: str = "none",
    n_components: float | int | None = None,
) -> BaseEstimator:
    """Factory returning a (possibly compressed) regressor (MODL-01/02)."""
    return CompressedRegressor(base_model=base_model, method=method, n_components=n_components)


class _SGDQuantile(BaseEstimator, RegressorMixin):
    """Fast linear quantile regressor via mini-batch Adam/SGD on the pinball loss.

    A dependency-light replacement for ``QuantileRegressor`` (whose HiGHS LP solver is
    far too slow on ~38k rows). Runs multi-epoch mini-batch optimization with proper
    L2 regularization and decaying step size for accurate 5-quantile spread.
    """

    def __init__(
        self,
        quantile: float = 0.5,
        alpha: float = 1e-4,
        max_iter: int = 500,
        batch_size: int = 512,
        n_epochs: int = 25,
        lr: float = 0.05,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.quantile = quantile
        self.alpha = alpha
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SGDQuantile":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        n, d = X_arr.shape
        q = float(self.quantile)
        self.mean_ = X_arr.mean(axis=0)
        self.scale_ = X_arr.std(axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        Xs = (X_arr - self.mean_) / self.scale_

        coef = np.zeros(d, dtype=float)
        intercept = float(np.quantile(y_arr, q)) if y_arr.size else 0.0
        if n == 0:
            self.coef_ = coef
            self.intercept_ = intercept
            return self

        rng = np.random.default_rng(self.random_state)
        eff_batch = min(self.batch_size, max(16, n // 10))
        eff_batch = min(eff_batch, n)

        # Adam moments for stable, fast convergence across diverse feature/target scales.
        m_w = np.zeros(d, dtype=float)
        v_w = np.zeros(d, dtype=float)
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for epoch in range(self.n_epochs):
            perm = rng.permutation(n)
            lr_epoch = self.lr / (1.0 + 0.05 * epoch)
            for start in range(0, n, eff_batch):
                idx = perm[start : start + eff_batch]
                xb = Xs[idx]
                yb = y_arr[idx]
                err = yb - (xb @ coef + intercept)
                # Pinball subgradient wrt prediction: -q if err > 0 else (1 - q).
                g = np.where(err > 0.0, -q, 1.0 - q)
                grad_w = (xb.T @ g) / len(idx) + self.alpha * coef
                grad_b = float(np.mean(g))

                step += 1
                m_w = beta1 * m_w + (1.0 - beta1) * grad_w
                v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

                m_w_hat = m_w / (1.0 - beta1**step)
                v_w_hat = v_w / (1.0 - beta2**step)
                m_b_hat = m_b / (1.0 - beta1**step)
                v_b_hat = v_b / (1.0 - beta2**step)

                coef -= lr_epoch * m_w_hat / (np.sqrt(v_w_hat) + eps)
                intercept -= lr_epoch * m_b_hat / (np.sqrt(v_b_hat) + eps)

        self.coef_ = coef
        self.intercept_ = intercept
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        Xs = (X_arr - self.mean_) / self.scale_
        return Xs @ self.coef_ + self.intercept_


class QuantileRegressorEnsemble(BaseEstimator, RegressorMixin):
    """Fit one quantile regressor per level for calibrated intervals (MODL-03).

    Uses a fast SGD pinball regressor per level (the HiGHS LP solver is orders of
    magnitude slower on full-market row counts). Crossing is measured by the runner
    and repaired by monotone sorting in ``apply_offsets``.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
        alpha: float = 1e-4,
    ) -> None:
        self.quantiles = quantiles
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileRegressorEnsemble":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.models_ = []
        for q in self.quantiles:
            m = _SGDQuantile(quantile=float(q), alpha=self.alpha)
            m.fit(X_arr, y_arr)
            self.models_.append(m)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions shaped ``(n_rows, n_quantiles)`` in ``self.quantiles`` order."""
        X_arr = np.asarray(X, dtype=float)
        cols = [np.asarray(m.predict(X_arr), dtype=float) for m in self.models_]
        return np.column_stack(cols)


__all__ = [
    "RANDOM_STATE",
    "BASE_MODELS",
    "CompressedRegressor",
    "QuantileRegressorEnsemble",
    "build_model",
    "clone",
]