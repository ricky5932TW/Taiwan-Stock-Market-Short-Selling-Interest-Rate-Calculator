"""Live single-symbol SBL lending rate inference engine (Phase 5, SYST-01 / SYST-02).

Loads pre-trained Phase 2 (MODL-04) and Phase 3 (GAME-01 / GAME-02) model artifacts
once and caches them in memory. Fetches or loads causal historical SBL, OHLCV, and
margin data, computes strictly <= t features via Phase 1's pure build_symbol_features,
and outputs 1/3/5/20-day recommended lending rates and conservative/balanced/aggressive
quantile strategies with expected fill probabilities.

No model training happens in this module (D-02).
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Ensure src/ is importable whether invoked as `sbl_calc.inference` or `src.sbl_calc.inference`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from game.expected_return import ExpectedReturn, ExpectedReturnModel, OpportunityCostModel
from game.fill_probability import FillProbabilityPipeline
from game.optimizer import optimize_r
from game.quantile_strategy import DEFAULT_QUANTILES, QuantileStrategy, build_quantile_strategies
from sbl_calc.config import HORIZONS, LOOKBACK_WINDOWS, RATE_MAX_PCT, RATE_MIN_PCT, PipelineConfig
from sbl_calc.data.market_fetcher import (
    fetch_finmind_market_margin,
    fetch_finmind_stock_margin,
    fetch_yahoo_daily_bars,
)
from sbl_calc.data.sbl_fetcher import (
    UpstreamError,
    aggregate_sbl_daily,
    fetch_sbl_day_twse,
    load_sbl_from_csv,
)
from sbl_calc.features.builder import build_symbol_features, list_feature_columns

STRICT_TW_SYMBOL_RE = re.compile(r"^[0-9]{4,6}[A-Z]?$")
DEFAULT_MODEL_BUNDLE_PATH = _PROJECT_ROOT / "data" / "processed" / "phase2_model_bundle.joblib"
DEFAULT_HAZARD_MODEL_PATH = _PROJECT_ROOT / "models" / "hazard_rate_model.pkl"
DEFAULT_OPTIMAL_RATES_PATH = _PROJECT_ROOT / "models" / "optimal_rates.json"
DEFAULT_SBL_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "sbl_daily_clean.parquet"
DEFAULT_OHLCV_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "ohlcv.parquet"
DEFAULT_STOCK_MARGIN_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "stock_margin.parquet"
DEFAULT_MARKET_MARGIN_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "market_margin.parquet"

STRATEGY_LABELS: dict[str, str] = {
    "conservative": "保守",
    "balanced": "平衡",
    "aggressive": "積極",
}

_model_cache_lock = threading.Lock()
_model_cache: dict[str, Any] = {}


class ModelLoadError(RuntimeError):
    """Raised when a required pre-trained model artifact cannot be loaded safely."""


def normalize_tw_symbol(raw_symbol: str) -> str:
    """Normalize and strictly validate a Taiwan stock/ETF symbol (T-05-01)."""
    if not isinstance(raw_symbol, str):
        raise ValueError("股票代號必須為字串")
    s = unicodedata.normalize("NFKC", raw_symbol).strip().upper()
    s = re.sub(r"\s*:\s*", ":", s)
    for prefix in ("TW:", "TWSE:", "TPE:", "TWO:", "TPEX:", "OTC:"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    if s.endswith(".TWO"):
        s = s[:-4]
    elif s.endswith(".TW"):
        s = s[:-3]
    if ".." in s or "/" in s or "\\" in s or not STRICT_TW_SYMBOL_RE.fullmatch(s):
        raise ValueError(f"無效的台股代號格式: {raw_symbol!r}（僅接受 4–6 碼數字及可選大寫字母，如 2330、00878）")
    return s


def _validate_trusted_local_path(path: Path, allowed_roots: tuple[Path, ...] | None = None) -> Path:
    """Verify model artifact path resolves inside trusted local directories (T-05-03, T-05-05)."""
    resolved = Path(path).resolve()
    if allowed_roots is not None:
        roots = tuple(Path(r).resolve() for r in allowed_roots)
        if not any(resolved == root or root in resolved.parents for root in roots):
            raise ModelLoadError(f"拒絕載入非受信任路徑的模型檔案: {resolved}")
    if not resolved.is_file():
        raise ModelLoadError(f"找不到已訓練模型檔案: {resolved}")
    return resolved


def load_models(
    *,
    model_bundle_path: Path | str = DEFAULT_MODEL_BUNDLE_PATH,
    hazard_model_path: Path | str = DEFAULT_HAZARD_MODEL_PATH,
    force_reload: bool = False,
    allow_external_paths: bool = False,
) -> dict[str, Any]:
    """Load Phase 2 model bundle and Phase 3 hazard rate pipeline once and cache in memory (T-05-07)."""
    p2_path = Path(model_bundle_path)
    h_path = Path(hazard_model_path)
    cache_key = f"{p2_path.resolve()}|{h_path.resolve()}"

    with _model_cache_lock:
        if not force_reload and cache_key in _model_cache:
            return _model_cache[cache_key]

    trusted_roots = None if allow_external_paths else (_PROJECT_ROOT / "data" / "processed", _PROJECT_ROOT / "models")
    p2_resolved = _validate_trusted_local_path(p2_path, allowed_roots=trusted_roots)
    h_resolved = _validate_trusted_local_path(h_path, allowed_roots=trusted_roots)

    try:
        phase2_bundle = joblib.load(p2_resolved)
    except Exception as exc:
        raise ModelLoadError(f"Phase 2 模型檔案載入失敗 ({p2_resolved.name}): {exc}") from exc

    if not isinstance(phase2_bundle, dict) or "cells" not in phase2_bundle:
        raise ModelLoadError(f"Phase 2 模型檔案結構異常: 缺少 cells 欄位")

    try:
        hazard_pipeline = FillProbabilityPipeline.from_model_path(h_resolved)
    except Exception as exc:
        raise ModelLoadError(f"Phase 3 風險函數模型載入失敗 ({h_resolved.name}): {exc}") from exc

    train_end = str(phase2_bundle.get("train_end", "unknown"))
    schema_ver = phase2_bundle.get("schema_version", 1)
    loaded = {
        "phase2_bundle": phase2_bundle,
        "hazard_pipeline": hazard_pipeline,
        "model_version": f"sbl-v{schema_ver} (train_end={train_end})",
        "phase2_path": str(p2_resolved),
        "hazard_path": str(h_resolved),
    }
    with _model_cache_lock:
        _model_cache[cache_key] = loaded
    return loaded


def clear_model_cache() -> None:
    """Clear in-memory model cache (primarily for tests)."""
    with _model_cache_lock:
        _model_cache.clear()


class _FeatureConditionedExpectedReturn(ExpectedReturnModel):
    """ExpectedReturnModel bound to a specific symbol's causal feature vector <= t."""

    def __init__(
        self,
        pipeline: FillProbabilityPipeline,
        feature_vector: np.ndarray,
        cost_model: OpportunityCostModel | None = None,
    ) -> None:
        super().__init__(pipeline=pipeline, cost_model=cost_model)
        self._feature_vector = feature_vector

    def expected_return(self, r: float, H: int) -> ExpectedReturn:
        r = float(r)
        H = int(H)
        result = self.pipeline.predict(r=r, features=self._feature_vector, H=H, enforce_monotone=True)
        fill_prob = float(result.fill_probability)
        cost = float(self.cost_model(H))
        er = r * fill_prob - cost
        return ExpectedReturn(
            r=r,
            H=H,
            fill_probability=fill_prob,
            opportunity_cost=cost,
            expected_return=float(er),
        )


def _load_local_symbol_parquet(path: Path, symbol: str | None = None) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    if symbol is not None and "symbol" in df.columns:
        df = df[df["symbol"].astype(str).str.upper() == symbol].copy()
    return df.reset_index(drop=True)


def _fetch_recent_twse_sbl(symbol: str, cfg: PipelineConfig, lookback_days: int = 10) -> pd.DataFrame:
    """Fetch the most recent trading days of TWSE SBL trades for a symbol (best effort)."""
    frames: list[pd.DataFrame] = []
    today = date.today()
    checked = 0
    offset = 0
    while checked < lookback_days and offset < lookback_days * 2:
        d = today - timedelta(days=offset)
        offset += 1
        if d.weekday() >= 5:
            continue
        checked += 1
        try:
            part = fetch_sbl_day_twse(
                d.isoformat(),
                cfg.raw_cache_dir,
                delay_sec=0.0,
                stock_no=symbol,
                max_retries=1,
                timeout=6.0,
            )
            if not part.empty:
                frames.append(part)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return aggregate_sbl_daily(pd.concat(frames, ignore_index=True))


def _gather_symbol_frames(
    symbol: str,
    *,
    cfg: PipelineConfig,
    use_live_fetch: bool = True,
    sbl_df: pd.DataFrame | None = None,
    ohlcv_df: pd.DataFrame | None = None,
    margin_df: pd.DataFrame | None = None,
    market_margin_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], list[str]]:
    """Collect SBL, OHLCV, stock margin, and market margin frames with clear source tracing."""
    sources: dict[str, str] = {}
    warnings: list[str] = []

    # 1. SBL daily data
    if sbl_df is not None:
        sbl = sbl_df.copy()
        sources["sbl"] = "injected"
    else:
        sbl_local = _load_local_symbol_parquet(DEFAULT_SBL_PARQUET_PATH, symbol=symbol)
        sbl_parts = [sbl_local] if not sbl_local.empty else []
        sbl_src = "local_cache" if not sbl_local.empty else "none"
        if use_live_fetch:
            live_sbl = _fetch_recent_twse_sbl(symbol, cfg, lookback_days=5)
            if not live_sbl.empty:
                sbl_parts.append(live_sbl)
                sbl_src = "TWSE_live+local_cache" if not sbl_local.empty else "TWSE_live"
        if sbl_parts:
            sbl = pd.concat(sbl_parts, ignore_index=True)
            if "trade_date" in sbl.columns:
                sbl = sbl.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")
        else:
            sbl = pd.DataFrame()
        sources["sbl"] = sbl_src

    # 2. OHLCV price data (Yahoo Finance)
    if ohlcv_df is not None:
        ohlcv = ohlcv_df.copy()
        sources["price"] = "injected"
    else:
        ohlcv = pd.DataFrame()
        if use_live_fetch:
            try:
                ohlcv = fetch_yahoo_daily_bars(
                    symbol,
                    cfg.raw_cache_dir,
                    rng="2y",
                    delay_sec=0.0,
                    max_retries=2,
                    timeout=10.0,
                )
                if not ohlcv.empty:
                    sources["price"] = "Yahoo Finance"
            except Exception as exc:
                warnings.append(f"Yahoo Finance 股價抓取失敗，改用本地快取 ({exc})")
        if ohlcv.empty:
            ohlcv = _load_local_symbol_parquet(DEFAULT_OHLCV_PARQUET_PATH, symbol=symbol)
            sources["price"] = "local_cache" if not ohlcv.empty else "unavailable"

    # 3. Stock margin balance (FinMind)
    if margin_df is not None:
        margin = margin_df.copy()
        sources["margin"] = "injected"
    else:
        margin = pd.DataFrame()
        if use_live_fetch:
            try:
                margin = fetch_finmind_stock_margin(
                    symbol,
                    cfg.raw_cache_dir,
                    delay_sec=0.0,
                    max_retries=2,
                    timeout=10.0,
                )
                if not margin.empty:
                    sources["margin"] = "FinMind"
            except Exception as exc:
                warnings.append(f"FinMind 融資資料抓取失敗，改用本地快取 ({exc})")
        if margin.empty:
            margin = _load_local_symbol_parquet(DEFAULT_STOCK_MARGIN_PARQUET_PATH, symbol=symbol)
            sources["margin"] = "local_cache" if not margin.empty else "unavailable"

    # 4. Market margin balance (FinMind)
    if market_margin_df is not None:
        mkt_margin = market_margin_df.copy()
        sources["market_margin"] = "injected"
    else:
        mkt_margin = pd.DataFrame()
        if use_live_fetch:
            try:
                mkt_margin = fetch_finmind_market_margin(
                    cfg.raw_cache_dir,
                    delay_sec=0.0,
                    max_retries=1,
                    timeout=10.0,
                )
                if not mkt_margin.empty:
                    sources["market_margin"] = "FinMind"
            except Exception:
                pass
        if mkt_margin.empty:
            mkt_margin = _load_local_symbol_parquet(DEFAULT_MARKET_MARGIN_PARQUET_PATH, symbol=None)
            sources["market_margin"] = "local_cache" if not mkt_margin.empty else "unavailable"

    return sbl, ohlcv, margin, mkt_margin, sources, warnings


def _merge_symbol_panel(
    symbol: str,
    sbl: pd.DataFrame,
    ohlcv: pd.DataFrame,
    margin: pd.DataFrame,
    mkt_margin: pd.DataFrame,
) -> pd.DataFrame:
    """Merge single-symbol SBL, OHLCV, and margin series on trade_date (causal, no backfill)."""
    date_sets: list[pd.Series] = []
    for frame in (ohlcv, sbl):
        if frame is not None and not frame.empty and "trade_date" in frame.columns:
            date_sets.append(frame["trade_date"].astype(str))
    if not date_sets:
        return pd.DataFrame()

    all_dates = sorted(set(pd.concat(date_sets, ignore_index=True).dropna().tolist()))
    panel = pd.DataFrame({"trade_date": all_dates, "symbol": symbol})

    if ohlcv is not None and not ohlcv.empty:
        ohlcv_cols = [c for c in ("trade_date", "open", "high", "low", "close", "volume") if c in ohlcv.columns]
        panel = panel.merge(
            ohlcv[ohlcv_cols].drop_duplicates(subset=["trade_date"], keep="last"),
            on="trade_date",
            how="left",
        )

    if sbl is not None and not sbl.empty:
        sbl_cols = [
            c
            for c in ("trade_date", "vwap_rate", "max_rate", "min_rate", "median_rate", "total_shares", "trade_count")
            if c in sbl.columns
        ]
        panel = panel.merge(
            sbl[sbl_cols].drop_duplicates(subset=["trade_date"], keep="last"),
            on="trade_date",
            how="left",
        )

    if margin is not None and not margin.empty and "trade_date" in margin.columns:
        m_cols = [c for c in ("trade_date", "margin_balance", "short_sale_balance") if c in margin.columns]
        panel = panel.merge(
            margin[m_cols].drop_duplicates(subset=["trade_date"], keep="last"),
            on="trade_date",
            how="left",
        )

    if mkt_margin is not None and not mkt_margin.empty and "trade_date" in mkt_margin.columns:
        mm_cols = [c for c in ("trade_date", "market_margin_balance_bn") if c in mkt_margin.columns]
        panel = panel.merge(
            mkt_margin[mm_cols].drop_duplicates(subset=["trade_date"], keep="last"),
            on="trade_date",
            how="left",
        )

    return panel.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def _predict_phase2_rate(
    phase2_bundle: dict[str, Any],
    latest_features: pd.DataFrame,
    horizon: int,
    preferred_lookbacks: tuple[int, ...] = (20, 60, 5, 120, 240),
) -> tuple[float | None, int | None]:
    """Predict conditional lending rate for horizon H using Phase 2 exported cell model."""
    cells = phase2_bundle.get("cells") or {}
    for lb in preferred_lookbacks:
        key = f"L{lb}_H{horizon}"
        cell = cells.get(key)
        if not cell:
            continue
        feats: list[str] = cell["feature_columns"]
        medians: dict[str, float | None] = cell.get("medians") or {}
        row = pd.DataFrame(index=[0])
        for col in feats:
            val = latest_features[col].iloc[-1] if col in latest_features.columns else np.nan
            num = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
            if pd.isna(num) or not math.isfinite(float(num)):
                med = medians.get(col)
                num = 0.0 if med is None or not math.isfinite(float(med)) else float(med)
            row[col] = [float(num)]
        x_arr = row[feats].to_numpy(dtype=float)
        scaler = cell.get("scaler")
        if scaler is not None:
            x_arr = scaler.transform(x_arr)
        pred = float(np.asarray(cell["model"].predict(x_arr), dtype=float).ravel()[0])
        if math.isfinite(pred):
            return float(np.clip(pred, RATE_MIN_PCT, RATE_MAX_PCT)), lb
    return None, None


def _build_hazard_feature_vector(
    hazard_pipeline: FillProbabilityPipeline,
    latest_features: pd.DataFrame,
    phase2_bundle: dict[str, Any],
) -> np.ndarray:
    """Align the latest causal feature row to the Phase 3 hazard rate pipeline's feature_columns."""
    cols = list(hazard_pipeline.feature_columns or list_feature_columns(LOOKBACK_WINDOWS))
    if cols and cols[0] == "rate":
        cols = cols[1:]

    # Collect fallback medians from Phase 2 cells if any column is NaN.
    fallback_medians: dict[str, float] = {}
    for cell in (phase2_bundle.get("cells") or {}).values():
        for k, v in (cell.get("medians") or {}).items():
            if k not in fallback_medians and v is not None and math.isfinite(float(v)):
                fallback_medians[k] = float(v)

    vals: list[float] = []
    for col in cols:
        raw = latest_features[col].iloc[-1] if col in latest_features.columns else np.nan
        num = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
        if pd.isna(num) or not math.isfinite(float(num)):
            num = fallback_medians.get(col, 0.0)
        vals.append(float(num))
    return np.asarray(vals, dtype=float).reshape(1, -1)


def _safe_float(val: Any, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def run_inference(
    symbol: str,
    *,
    cfg: PipelineConfig | None = None,
    use_live_fetch: bool = True,
    model_bundle_path: Path | str = DEFAULT_MODEL_BUNDLE_PATH,
    hazard_model_path: Path | str = DEFAULT_HAZARD_MODEL_PATH,
    allow_external_paths: bool = False,
    sbl_df: pd.DataFrame | None = None,
    ohlcv_df: pd.DataFrame | None = None,
    margin_df: pd.DataFrame | None = None,
    market_margin_df: pd.DataFrame | None = None,
    opportunity_cost_annual_pct: float = 2.0,
) -> dict[str, Any]:
    """Run end-to-end live inference for a single Taiwan stock/ETF symbol.

    Returns a structured dictionary with:
    - available: bool (False when missing data, non-SBL-active, or model error)
    - status: 'ok' | 'partial' | 'unavailable' | 'error'
    - reason: explicit status prompt when unavailable/partial/error (never silent degradation)
    - horizons: {'1', '3', '5', '20'} recommended rates, expected returns, and strategies
    - quantile_strategies: {'conservative', 'balanced', 'aggressive'} across horizons
    - model_version, inference_at, as_of_date, source, market_summary
    """
    inference_at = datetime.now(timezone.utc).isoformat()
    pipeline_cfg = cfg or PipelineConfig()

    try:
        norm_symbol = normalize_tw_symbol(symbol)
    except ValueError as exc:
        return {
            "symbol": str(symbol),
            "available": False,
            "status": "error",
            "reason": str(exc),
            "horizons": {},
            "quantile_strategies": {},
            "model_version": None,
            "inference_at": inference_at,
            "source": {"sbl": "none", "price": "none", "margin": "none"},
        }

    # Load pre-trained models (cached in memory after first load).
    try:
        models = load_models(
            model_bundle_path=model_bundle_path,
            hazard_model_path=hazard_model_path,
            allow_external_paths=allow_external_paths,
        )
    except ModelLoadError as exc:
        return {
            "symbol": norm_symbol,
            "available": False,
            "status": "error",
            "reason": f"模型載入失敗：{exc}",
            "horizons": {},
            "quantile_strategies": {},
            "model_version": None,
            "inference_at": inference_at,
            "source": {"sbl": "none", "price": "none", "margin": "none", "model": "error"},
        }

    sbl, ohlcv, margin, mkt_margin, sources, warnings = _gather_symbol_frames(
        norm_symbol,
        cfg=pipeline_cfg,
        use_live_fetch=use_live_fetch,
        sbl_df=sbl_df,
        ohlcv_df=ohlcv_df,
        margin_df=margin_df,
        market_margin_df=market_margin_df,
    )
    sources["model"] = models["model_version"]

    has_sbl = bool(
        sbl is not None
        and not sbl.empty
        and "vwap_rate" in sbl.columns
        and pd.to_numeric(sbl["vwap_rate"], errors="coerce").notna().any()
    )
    has_price = bool(
        ohlcv is not None
        and not ohlcv.empty
        and "close" in ohlcv.columns
        and pd.to_numeric(ohlcv["close"], errors="coerce").notna().any()
    )
    has_margin = bool(
        margin is not None
        and not margin.empty
        and "margin_balance" in margin.columns
        and pd.to_numeric(margin["margin_balance"], errors="coerce").notna().any()
    )

    if not has_sbl and not has_price:
        return {
            "symbol": norm_symbol,
            "available": False,
            "status": "unavailable",
            "reason": f"查無標的 {norm_symbol} 的借券成交與股價資料，請確認代號是否正確或稍後再試。",
            "warnings": warnings,
            "horizons": {},
            "quantile_strategies": {},
            "model_version": models["model_version"],
            "inference_at": inference_at,
            "source": sources,
        }

    if not has_sbl:
        latest_close = _safe_float(pd.to_numeric(ohlcv["close"], errors="coerce").dropna().iloc[-1], 2)
        return {
            "symbol": norm_symbol,
            "available": False,
            "status": "unavailable",
            "reason": f"此標的 ({norm_symbol}) 無借券成交資料（非借券活躍標的），不進行偽填補或隱性降級。",
            "warnings": warnings,
            "horizons": {},
            "quantile_strategies": {},
            "model_version": models["model_version"],
            "inference_at": inference_at,
            "source": sources,
            "market_summary": {
                "latest_close": latest_close,
                "has_sbl": False,
                "has_price": True,
                "has_margin": has_margin,
            },
        }

    panel = _merge_symbol_panel(norm_symbol, sbl, ohlcv, margin, mkt_margin)
    if panel.empty:
        return {
            "symbol": norm_symbol,
            "available": False,
            "status": "unavailable",
            "reason": f"標的 {norm_symbol} 無法對齊有效交易日資料，無法執行推論。",
            "warnings": warnings,
            "horizons": {},
            "quantile_strategies": {},
            "model_version": models["model_version"],
            "inference_at": inference_at,
            "source": sources,
        }

    # Build strictly causal (<= t) features using Phase 1's pure function (D-04, T-05-04).
    feat_df = build_symbol_features(panel, lookback_windows=pipeline_cfg.lookback_windows)
    latest_row = feat_df.iloc[[-1]].copy()
    as_of_date = str(latest_row["trade_date"].iloc[0]) if "trade_date" in latest_row.columns else None

    phase2_bundle = models["phase2_bundle"]
    hazard_pipeline: FillProbabilityPipeline = models["hazard_pipeline"]
    x_hazard = _build_hazard_feature_vector(hazard_pipeline, latest_row, phase2_bundle)
    cost_model = OpportunityCostModel(annual_rate_pct=opportunity_cost_annual_pct)
    er_model = _FeatureConditionedExpectedReturn(hazard_pipeline, x_hazard, cost_model=cost_model)

    horizons_out: dict[str, dict[str, Any]] = {}
    quantile_strategies_out: dict[str, dict[str, Any]] = {
        name: {"label": STRATEGY_LABELS[name], "quantile": float(q), "by_horizon": {}}
        for name, q in DEFAULT_QUANTILES.items()
    }

    for h in HORIZONS:
        pred_rate, used_lb = _predict_phase2_rate(phase2_bundle, latest_row, h)
        opt = optimize_r(er_model, h, rate_min=RATE_MIN_PCT, rate_max=RATE_MAX_PCT)
        strats: dict[str, QuantileStrategy] = build_quantile_strategies(
            er_model, h, quantiles=DEFAULT_QUANTILES, rate_min=RATE_MIN_PCT, rate_max=RATE_MAX_PCT
        )
        # Anchor balanced recommendation with Phase 2 conditional rate when hazard surface is flat.
        strat_payload: dict[str, dict[str, Any]] = {}
        for sname, sobj in strats.items():
            item = {
                "name": sname,
                "label": STRATEGY_LABELS[sname],
                "quantile": round(float(sobj.quantile), 4),
                "recommended_rate_pct": round(float(sobj.r_recommended), 4),
                "expected_fill_rate": round(float(sobj.expected_fill_rate), 4),
                "expected_return": round(float(sobj.expected_return), 4),
            }
            strat_payload[sname] = item
            quantile_strategies_out[sname]["by_horizon"][str(h)] = item

        horizons_out[str(h)] = {
            "horizon_days": int(h),
            "predicted_rate_pct": _safe_float(pred_rate, 4),
            "model_lookback_days": used_lb,
            "optimal_rate_pct": round(float(opt.r_star), 4),
            "expected_return_max": round(float(opt.expected_return_max), 4),
            "strategies": strat_payload,
        }

    # Populate primary 5-day summary on each quantile strategy for quick card rendering.
    for sname in quantile_strategies_out:
        primary = quantile_strategies_out[sname]["by_horizon"].get("5") or next(
            iter(quantile_strategies_out[sname]["by_horizon"].values()), {}
        )
        quantile_strategies_out[sname]["recommended_rate_pct"] = primary.get("recommended_rate_pct")
        quantile_strategies_out[sname]["expected_fill_rate"] = primary.get("expected_fill_rate")
        quantile_strategies_out[sname]["expected_return"] = primary.get("expected_return")

    partial_reasons: list[str] = []
    if not has_price:
        partial_reasons.append("缺少股價資料，波動率特徵使用訓練期中位數")
    if not has_margin:
        partial_reasons.append("缺少個股融資餘額資料，融資特徵使用訓練期中位數")

    status = "partial" if partial_reasons else "ok"
    reason = "；".join(partial_reasons) if partial_reasons else None

    market_summary = {
        "as_of_date": as_of_date,
        "latest_close": _safe_float(latest_row["close"].iloc[0], 2) if "close" in latest_row.columns else None,
        "last_valid_vwap_rate": _safe_float(latest_row["last_valid_vwap_rate"].iloc[0], 4),
        "last_valid_max_rate": _safe_float(latest_row["last_valid_max_rate"].iloc[0], 4),
        "days_since_last_trade": _safe_float(latest_row["days_since_last_trade"].iloc[0], 1),
        "sbl_active_ratio_20d": _safe_float(latest_row["sbl_active_ratio_20d"].iloc[0], 4),
        "margin_balance": (
            _safe_float(latest_row["margin_balance"].iloc[0], 0)
            if "margin_balance" in latest_row.columns
            else None
        ),
        "has_sbl": True,
        "has_price": has_price,
        "has_margin": has_margin,
    }

    return {
        "symbol": norm_symbol,
        "available": True,
        "status": status,
        "reason": reason,
        "warnings": warnings,
        "as_of_date": as_of_date,
        "horizons": horizons_out,
        "quantile_strategies": quantile_strategies_out,
        "model_version": models["model_version"],
        "inference_at": inference_at,
        "source": sources,
        "market_summary": market_summary,
    }


__all__ = [
    "DEFAULT_HAZARD_MODEL_PATH",
    "DEFAULT_MODEL_BUNDLE_PATH",
    "ModelLoadError",
    "STRATEGY_LABELS",
    "clear_model_cache",
    "load_models",
    "normalize_tw_symbol",
    "run_inference",
]
