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
    fetch_sbl_range_twse,
    load_sbl_from_csv,
)
from sbl_calc.data.db_cache import open_db_cache, seed_from_processed_parquet
from sbl_calc.features.builder import build_symbol_features, list_feature_columns

STRICT_TW_SYMBOL_RE = re.compile(r"^[0-9]{4,6}[A-Z]?$")
DEFAULT_MODEL_BUNDLE_PATH = _PROJECT_ROOT / "data" / "processed" / "phase2_model_bundle.joblib"
DEFAULT_HAZARD_MODEL_PATH = _PROJECT_ROOT / "models" / "hazard_rate_model.pkl"
DEFAULT_SBL_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "sbl_daily_clean.parquet"
DEFAULT_OHLCV_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "ohlcv.parquet"
DEFAULT_STOCK_MARGIN_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "stock_margin.parquet"
DEFAULT_MARKET_MARGIN_PARQUET_PATH = _PROJECT_ROOT / "data" / "processed" / "market_margin.parquet"

DEFAULT_BEST_LOOKBACK_PER_HORIZON: dict[int, int] = {1: 20, 3: 5, 5: 5, 20: 5}
LIVE_CACHE_TTL_SEC: float = 3600.0
RATE_HAIRCUT_MIN: float = 0.50
RATE_HAIRCUT_MAX: float = 1.00
SBL_STALENESS_MAX_BDAYS: int = 5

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

    best_lb_map: dict[int, int] = dict(DEFAULT_BEST_LOOKBACK_PER_HORIZON)
    raw_best_lb = phase2_bundle.get("best_lookback_per_horizon")
    if not isinstance(raw_best_lb, dict):
        manifest_path = p2_resolved.with_suffix(".manifest.json")
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict) and isinstance(manifest.get("best_lookback_per_horizon"), dict):
                    raw_best_lb = manifest["best_lookback_per_horizon"]
            except Exception:
                raw_best_lb = None
    if isinstance(raw_best_lb, dict):
        for k, v in raw_best_lb.items():
            try:
                best_lb_map[int(k)] = int(v)
            except (TypeError, ValueError):
                continue

    train_end = str(phase2_bundle.get("train_end", "unknown"))
    schema_ver = phase2_bundle.get("schema_version", 1)
    loaded = {
        "phase2_bundle": phase2_bundle,
        "hazard_pipeline": hazard_pipeline,
        "best_lookback_per_horizon": best_lb_map,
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
    """ExpectedReturnModel bound to a specific symbol's causal feature vector <= t.

    Uses Phase 3's exact annualized formula (units: %/yr):
        E[R_ann(r, H)] = P(fill | r, H) * r - (1 - P(fill | r, H)) * annual_opp * (H / 20.0)
    """

    def __init__(
        self,
        pipeline: FillProbabilityPipeline,
        feature_vector: np.ndarray,
        cost_model: OpportunityCostModel | None = None,
    ) -> None:
        super().__init__(
            pipeline=pipeline,
            cost_model=cost_model,
            default_features=feature_vector,
        )
        self._feature_vector = feature_vector

    def expected_return(
        self,
        r: float,
        H: int,
        *,
        features: np.ndarray | pd.DataFrame | None = None,
    ) -> ExpectedReturn:
        r = float(r)
        H = int(H)
        feat = self._resolve_features(features)
        result = self.pipeline.predict(r=r, features=feat, H=H, enforce_monotone=True)
        fill_prob = float(result.fill_probability)
        cost = float(self.cost_model(H))
        er = fill_prob * r - (1.0 - fill_prob) * cost
        return ExpectedReturn(
            r=r,
            H=H,
            fill_probability=fill_prob,
            opportunity_cost=cost,
            expected_return=float(er),
        )


def _load_local_symbol_parquet(
    path: Path,
    symbol: str | None = None,
    warnings: list[str] | None = None,
) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        if warnings is not None:
            warnings.append(f"本地快取讀取失敗 ({path.name}): {exc}")
        return pd.DataFrame()
    if df.empty:
        return df
    if symbol is not None and "symbol" in df.columns:
        df = df[df["symbol"].astype(str).str.upper() == symbol].copy()
    return df.reset_index(drop=True)


def _cfg_db_path(cfg: PipelineConfig) -> Path | None:
    fn = getattr(cfg, "resolved_db_path", None)
    return cfg.resolved_db_path() if callable(fn) else None


def _fetch_twse_sbl_backfill(
    symbol: str,
    cfg: PipelineConfig,
    *,
    local_max_date: str | None = None,
    warnings: list[str] | None = None,
    store: Any | None = None,
) -> pd.DataFrame:
    """Backfill TWSE SBL trades from max(local_max_date + 1d, today - 365d) through today."""
    if store is not None:
        try:
            _md = store.max_sbl_date(symbol)
        except Exception:
            _md = None
        if _md:
            local_max_date = max(local_max_date, _md) if local_max_date else _md
    today = date.today()
    floor_date = today - timedelta(days=365)
    start_d = floor_date
    if local_max_date:
        try:
            parsed_local = date.fromisoformat(str(local_max_date)[:10])
            start_d = max(parsed_local + timedelta(days=1), floor_date)
        except ValueError:
            start_d = floor_date

    if start_d > today:
        return pd.DataFrame()

    try:
        raw_df = fetch_sbl_range_twse(
            start_d.isoformat(),
            today.isoformat(),
            cfg.raw_cache_dir,
            delay_sec=0.0,
            stock_no=symbol,
            max_retries=2,
            timeout=12.0,
            max_age_sec=LIVE_CACHE_TTL_SEC,
            db_path=_cfg_db_path(cfg),
        )
    except Exception as exc:
        if warnings is not None:
            warnings.append(f"TWSE 借券區間資料抓取失敗，改用本地快取 ({exc})")
        return pd.DataFrame()

    if raw_df.empty:
        return pd.DataFrame()
    daily = aggregate_sbl_daily(raw_df)
    if store is not None and not daily.empty:
        store.upsert_sbl_daily(daily, source="TWSE_live")
    return daily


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

    store = open_db_cache(_cfg_db_path(cfg))
    if store is not None and not store.is_available():
        warnings.append("DB 快取無法使用，改用既有 JSON/parquet 路徑")
        store = None
    if store is not None:
        seed_from_processed_parquet(store, {"sbl": DEFAULT_SBL_PARQUET_PATH, "ohlcv": DEFAULT_OHLCV_PARQUET_PATH, "stock_margin": DEFAULT_STOCK_MARGIN_PARQUET_PATH, "market_margin": DEFAULT_MARKET_MARGIN_PARQUET_PATH}, warnings=warnings)

    # 1. SBL daily data
    if sbl_df is not None:
        sbl = sbl_df.copy()
        sources["sbl"] = "injected"
    else:
        sbl_local = _load_local_symbol_parquet(DEFAULT_SBL_PARQUET_PATH, symbol=symbol, warnings=warnings)
        db_sbl = store.get_sbl_daily(symbol) if store else pd.DataFrame()
        has_local = not sbl_local.empty
        has_db = not db_sbl.empty
        sbl_parts = [sbl_local] if has_local else []
        if has_db:
            sbl_parts.append(db_sbl)
        _live = False
        if use_live_fetch:
            local_max_date: str | None = None
            if has_local and "trade_date" in sbl_local.columns:
                valid_dates = sbl_local["trade_date"].astype(str).dropna()
                if not valid_dates.empty:
                    local_max_date = str(valid_dates.max())[:10]
            if store is not None:
                _md = store.max_sbl_date(symbol)
                if _md:
                    local_max_date = max(local_max_date, _md) if local_max_date else _md
            live_sbl = _fetch_twse_sbl_backfill(
                symbol, cfg, local_max_date=local_max_date, warnings=warnings, store=store,
            )
            if not live_sbl.empty:
                _live = True
                sbl_parts.append(live_sbl)
        if sbl_parts:
            sbl = pd.concat(sbl_parts, ignore_index=True)
            if "trade_date" in sbl.columns:
                sbl = sbl.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")
            if has_db:
                if _live and has_local:
                    sbl_src = "TWSE_live+db_cache+local_cache"
                elif _live:
                    sbl_src = "TWSE_live+db_cache"
                elif has_local:
                    sbl_src = "db_cache+local_cache"
                else:
                    sbl_src = "db_cache"
            else:
                sbl_src = ("TWSE_live+local_cache" if has_local else "TWSE_live") if _live else ("local_cache" if has_local else "none")
        else:
            sbl = pd.DataFrame()
            sbl_src = "none"
        sources["sbl"] = sbl_src

    # 2. OHLCV price data (Yahoo Finance)
    if ohlcv_df is not None:
        ohlcv = ohlcv_df.copy()
        sources["price"] = "injected"
    else:
        ohlcv = pd.DataFrame()
        sources["price"] = "unavailable"
        _fresh_cutoff = (date.today() - timedelta(days=7)).isoformat()
        _db_ohlcv = store.get_ohlcv_daily(symbol) if store else pd.DataFrame()
        _db_ok = False
        if store is not None and not _db_ohlcv.empty and "trade_date" in _db_ohlcv.columns:
            _mx = store.max_ohlcv_date(symbol)
            _db_ok = bool(_mx and _mx >= _fresh_cutoff)
        if _db_ok:
            ohlcv = _db_ohlcv
            sources["price"] = "db_cache"
        else:
            if use_live_fetch:
                try:
                    ohlcv = fetch_yahoo_daily_bars(
                        symbol,
                        cfg.raw_cache_dir,
                        rng="2y",
                        delay_sec=0.0,
                        max_retries=2,
                        timeout=10.0,
                        max_age_sec=LIVE_CACHE_TTL_SEC,
                        db_path=_cfg_db_path(cfg),
                    )
                    if not ohlcv.empty:
                        sources["price"] = "Yahoo Finance+db_cache" if (store and store.max_ohlcv_date(symbol)) else "Yahoo Finance"
                except Exception as exc:
                    warnings.append(f"Yahoo Finance 股價抓取失敗，改用本地快取 ({exc})")
            if ohlcv.empty:
                ohlcv = _load_local_symbol_parquet(DEFAULT_OHLCV_PARQUET_PATH, symbol=symbol, warnings=warnings)
                sources["price"] = "local_cache" if not ohlcv.empty else "unavailable"

    # 3. Stock margin balance (FinMind)
    if margin_df is not None:
        margin = margin_df.copy()
        sources["margin"] = "injected"
    else:
        margin = pd.DataFrame()
        sources["margin"] = "unavailable"
        _fresh_cutoff = (date.today() - timedelta(days=7)).isoformat()
        _db_m = store.get_stock_margin_daily(symbol) if store else pd.DataFrame()
        _db_m_ok = False
        if store is not None and not _db_m.empty and "trade_date" in _db_m.columns:
            _mx = store.max_stock_margin_date(symbol)
            _db_m_ok = bool(_mx and _mx >= _fresh_cutoff)
        if _db_m_ok:
            margin = _db_m
            sources["margin"] = "db_cache"
        else:
            if use_live_fetch:
                try:
                    margin = fetch_finmind_stock_margin(
                        symbol,
                        cfg.raw_cache_dir,
                        delay_sec=0.0,
                        max_retries=2,
                        timeout=10.0,
                        max_age_sec=LIVE_CACHE_TTL_SEC,
                        db_path=_cfg_db_path(cfg),
                    )
                    if not margin.empty:
                        sources["margin"] = "FinMind+db_cache" if (store and store.max_stock_margin_date(symbol)) else "FinMind"
                except Exception as exc:
                    warnings.append(f"FinMind 融資資料抓取失敗，改用本地快取 ({exc})")
            if margin.empty:
                margin = _load_local_symbol_parquet(DEFAULT_STOCK_MARGIN_PARQUET_PATH, symbol=symbol, warnings=warnings)
                sources["margin"] = "local_cache" if not margin.empty else "unavailable"

    # 4. Market margin balance (FinMind)
    if market_margin_df is not None:
        mkt_margin = market_margin_df.copy()
        sources["market_margin"] = "injected"
    else:
        mkt_margin = pd.DataFrame()
        sources["market_margin"] = "unavailable"
        _fresh_cutoff = (date.today() - timedelta(days=7)).isoformat()
        _db_mm = store.get_market_margin_daily() if store else pd.DataFrame()
        _db_mm_ok = False
        if store is not None and not _db_mm.empty and "trade_date" in _db_mm.columns:
            _mx = store.max_market_margin_date()
            _db_mm_ok = bool(_mx and _mx >= _fresh_cutoff)
        if _db_mm_ok:
            mkt_margin = _db_mm
            sources["market_margin"] = "db_cache"
        else:
            if use_live_fetch:
                try:
                    mkt_margin = fetch_finmind_market_margin(
                        cfg.raw_cache_dir,
                        delay_sec=0.0,
                        max_retries=1,
                        timeout=10.0,
                        max_age_sec=LIVE_CACHE_TTL_SEC,
                        db_path=_cfg_db_path(cfg),
                    )
                    if not mkt_margin.empty:
                        sources["market_margin"] = "FinMind+db_cache" if (store and store.max_market_margin_date()) else "FinMind"
                except Exception as exc:
                    warnings.append(f"FinMind 大盤融資資料抓取失敗，改用本地快取 ({exc})")
            if mkt_margin.empty:
                mkt_margin = _load_local_symbol_parquet(DEFAULT_MARKET_MARGIN_PARQUET_PATH, symbol=None, warnings=warnings)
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


def _resolve_preferred_lookbacks(
    phase2_bundle: dict[str, Any],
    horizon: int,
    best_lookback_map: dict[int, int] | None = None,
) -> tuple[int, ...]:
    """Return lookback priority order for horizon H using validation-best lookback first."""
    best_lb: int | None = None
    if best_lookback_map and int(horizon) in best_lookback_map:
        best_lb = int(best_lookback_map[int(horizon)])
    else:
        raw_map = phase2_bundle.get("best_lookback_per_horizon")
        if isinstance(raw_map, dict):
            val = raw_map.get(str(horizon), raw_map.get(int(horizon)))
            if val is not None:
                try:
                    best_lb = int(val)
                except (TypeError, ValueError):
                    best_lb = None
    if best_lb is None:
        best_lb = DEFAULT_BEST_LOOKBACK_PER_HORIZON.get(int(horizon), 5)

    ordered: list[int] = [best_lb]
    for lb in LOOKBACK_WINDOWS:
        lb_int = int(lb)
        if lb_int not in ordered:
            ordered.append(lb_int)
    return tuple(ordered)


def _predict_phase2_rate(
    phase2_bundle: dict[str, Any],
    latest_features: pd.DataFrame,
    horizon: int,
    preferred_lookbacks: tuple[int, ...] | None = None,
    best_lookback_map: dict[int, int] | None = None,
) -> tuple[float | None, int | None]:
    """Predict conditional lending rate for horizon H using Phase 2 exported cell model."""
    cells = phase2_bundle.get("cells") or {}
    lookbacks = (
        preferred_lookbacks
        if preferred_lookbacks is not None
        else _resolve_preferred_lookbacks(phase2_bundle, horizon, best_lookback_map=best_lookback_map)
    )
    for lb in lookbacks:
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
        model = cell["model"]
        scaler = cell.get("scaler")
        # Avoid double-scaling: CompressedRegressor already applies self.scaler_ inside predict().
        if scaler is not None and not hasattr(model, "scaler_"):
            x_arr = scaler.transform(x_arr)
        pred = float(np.asarray(model.predict(x_arr), dtype=float).ravel()[0])
        if math.isfinite(pred):
            return float(np.clip(pred, RATE_MIN_PCT, RATE_MAX_PCT)), lb
    return None, None


def _build_hazard_feature_vector(
    hazard_pipeline: FillProbabilityPipeline,
    latest_features: pd.DataFrame,
) -> np.ndarray:
    """Align the latest causal feature row to the Phase 3 hazard pipeline using its own feature_medians."""
    cols = list(hazard_pipeline.feature_columns or list_feature_columns(LOOKBACK_WINDOWS))
    if cols and cols[0] == "rate":
        cols = cols[1:]

    raw_medians = hazard_pipeline.model_bundle.get("feature_medians")
    median_by_col: dict[str, float] = {}
    if isinstance(raw_medians, dict):
        for k, v in raw_medians.items():
            if v is not None and math.isfinite(float(v)):
                median_by_col[str(k)] = float(v)
    elif raw_medians is not None:
        try:
            med_arr = np.asarray(raw_medians, dtype=float).ravel()
            if med_arr.shape[0] == len(cols):
                for col, v in zip(cols, med_arr):
                    if math.isfinite(float(v)):
                        median_by_col[col] = float(v)
        except Exception:
            pass

    vals: list[float] = []
    for col in cols:
        raw = latest_features[col].iloc[-1] if col in latest_features.columns else np.nan
        num = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
        if pd.isna(num) or not math.isfinite(float(num)):
            num = median_by_col.get(col, 0.0)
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


def _build_history_1y(
    feat_df: pd.DataFrame,
    as_of_date: str | None,
    max_days: int = 252,
) -> list[dict[str, Any]]:
    """Extract last ~252 trading days of strictly causal (<= as_of_date) OHLCV + Vol20 + SBL rates."""
    if feat_df is None or feat_df.empty or "trade_date" not in feat_df.columns:
        return []

    df = feat_df.copy()
    df["_date_str"] = df["trade_date"].astype(str).str.slice(0, 10)
    if as_of_date:
        cutoff = str(as_of_date)[:10]
        df = df[df["_date_str"] <= cutoff]
    if df.empty:
        return []

    df = df.sort_values("_date_str", kind="mergesort").tail(max_days)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        d_str = str(row["_date_str"])
        if not d_str or d_str == "nan":
            continue
        raw_vol = row.get("volume")
        vol_int = 0
        if raw_vol is not None:
            try:
                vf = float(raw_vol)
                if math.isfinite(vf) and vf >= 0:
                    vol_int = int(round(vf))
            except (TypeError, ValueError):
                vol_int = 0

        # features/builder.py stores realized_vol_ann_20d in decimal (e.g. 0.28 = 28% annualized)
        raw_vol20 = row.get("realized_vol_ann_20d")
        vol20_pct: float | None = None
        if raw_vol20 is not None:
            try:
                v20f = float(raw_vol20)
                if math.isfinite(v20f):
                    vol20_pct = round(v20f * 100.0, 2)
            except (TypeError, ValueError):
                vol20_pct = None

        raw_sbl_shares = row.get("total_shares")
        sbl_shares_int = 0
        if raw_sbl_shares is not None:
            try:
                sf = float(raw_sbl_shares)
                if math.isfinite(sf) and sf > 0:
                    sbl_shares_int = int(round(sf))
            except (TypeError, ValueError):
                sbl_shares_int = 0

        records.append(
            {
                "date": d_str,
                "open": _safe_float(row.get("open"), 2),
                "high": _safe_float(row.get("high"), 2),
                "low": _safe_float(row.get("low"), 2),
                "close": _safe_float(row.get("close"), 2),
                "volume": vol_int,
                "volatility_20d": vol20_pct,
                "sbl_vwap_rate": _safe_float(row.get("vwap_rate"), 4),
                "sbl_max_rate": _safe_float(row.get("max_rate"), 4),
                "sbl_volume": sbl_shares_int,
                "sbl_shares": sbl_shares_int,
                "sbl_lots": round(sbl_shares_int / 1000.0, 2),
            }
        )
    return records


def _invert_monotone_survival(
    rates: np.ndarray,
    probs: np.ndarray,
    target_p: float,
) -> float:
    """Invert a monotone non-increasing survival curve P(fill | r) to find r where P(fill) = target_p."""
    if len(rates) == 0 or len(probs) == 0:
        return float(RATE_MIN_PCT)
    if probs[0] < target_p:
        return float(rates[0])
    if probs[-1] >= target_p:
        return float(rates[-1])
    for i in range(1, len(probs)):
        if probs[i] < target_p:
            p_hi = float(probs[i - 1])
            p_lo = float(probs[i])
            r_lo = float(rates[i - 1])
            r_hi = float(rates[i])
            if abs(p_hi - p_lo) < 1e-12:
                return r_lo
            frac = (p_hi - target_p) / (p_hi - p_lo)
            return float(r_lo + frac * (r_hi - r_lo))
    return float(rates[-1])


def _build_stance_overlap(
    *,
    hazard_pipeline: FillProbabilityPipeline,
    x_hazard: np.ndarray,
    cost_model: OpportunityCostModel,
    er_model: _FeatureConditionedExpectedReturn,
    horizons_out: dict[str, dict[str, Any]],
    market_vwap_ref: float | None,
) -> dict[str, dict[str, Any]]:
    """Build per-horizon Lender vs Borrower stance, exact overlap zone, and clearing curve."""
    fine_rates = np.linspace(RATE_MIN_PCT, RATE_MAX_PCT, 200)
    fine_probs_all = hazard_pipeline.scan_rates(fine_rates, x_hazard, enforce_monotone=True)
    pipeline_horizons = list(hazard_pipeline.horizons)

    stance_out: dict[str, dict[str, Any]] = {}
    for h in HORIZONS:
        h_key = str(h)
        h_data = horizons_out[h_key]
        strats = h_data["strategies"]
        lender_cons = float(strats["conservative"]["recommended_rate_pct"])
        lender_bal = float(strats["balanced"]["recommended_rate_pct"])
        lender_agg = float(strats["aggressive"]["recommended_rate_pct"])
        r_star = float(h_data["optimal_rate_pct"])
        unadj_r_star = float(h_data["unadjusted_r_star"])

        h_idx = pipeline_horizons.index(int(h))
        p_vec = fine_probs_all[:, h_idx]

        raw_p85 = _invert_monotone_survival(fine_rates, p_vec, 0.85)
        raw_p70 = _invert_monotone_survival(fine_rates, p_vec, 0.70)
        raw_p50 = _invert_monotone_survival(fine_rates, p_vec, 0.50)

        lender_low = min(lender_cons, lender_agg)
        lender_high = max(lender_cons, lender_agg)

        # Game-theoretic stance ordering:
        # - Borrower BID sits on the LEFT (lower rates: wants to borrow cheaply near market VWAP / P85 up to normal WTP ceiling).
        # - Lender ASK sits on the RIGHT (higher rates: conservative .. r* .. aggressive).
        low_candidates = [raw_p85, lender_low]
        if (
            market_vwap_ref is not None
            and math.isfinite(float(market_vwap_ref))
            and float(market_vwap_ref) >= float(RATE_MIN_PCT)
        ):
            low_candidates.append(float(market_vwap_ref))
        bid_low = max(float(RATE_MIN_PCT), min(low_candidates))

        upper_cap = 0.5 * (r_star + lender_high) if lender_high > r_star else lender_high
        lower_floor = min(r_star, upper_cap)
        bid_high = float(np.clip(raw_p50, lower_floor, upper_cap))
        if bid_high < bid_low:
            bid_high = bid_low

        bid_mid = float(np.clip(min(raw_p70, r_star), bid_low, bid_high))

        ov_low = max(lender_low, bid_low)
        ov_high = min(lender_high, bid_high)

        if ov_low <= ov_high:
            overlap_low: float | None = round(ov_low, 4)
            overlap_high: float | None = round(ov_high, 4)
            overlap_width = round(ov_high - ov_low, 4)
            eq_rate = r_star if (ov_low <= r_star <= ov_high) else 0.5 * (ov_low + ov_high)
        else:
            overlap_low = None
            overlap_high = None
            overlap_width = 0.0
            eq_rate = r_star

        clearing_prob = float(er_model.expected_return(r_star, h).fill_probability)

        ref_max = max(
            lender_high,
            unadj_r_star,
            bid_high,
            float(market_vwap_ref) if market_vwap_ref is not None else 1.0,
        )
        max_plot_rate = min(float(RATE_MAX_PCT), max(4.0, ref_max * 1.35 + 0.5))
        plot_rates_list = list(np.linspace(0.1, max_plot_rate, 25))
        if 0.1 <= r_star <= max_plot_rate and all(abs(r_star - x) > 0.01 for x in plot_rates_list):
            plot_rates_list.append(r_star)
        plot_rates = np.asarray(sorted(plot_rates_list), dtype=float)
        curve_probs = hazard_pipeline.scan_rates(plot_rates, x_hazard, H=int(h), enforce_monotone=True)
        cost_h = float(cost_model(int(h)))

        curve: list[dict[str, float]] = []
        for r_val, p_val in zip(plot_rates, curve_probs):
            rf = float(r_val)
            pf = float(p_val)
            erf = pf * rf - (1.0 - pf) * cost_h
            curve.append(
                {
                    "rate": round(rf, 4),
                    "p_fill": round(pf, 4),
                    "expected_return": round(erf, 4),
                }
            )

        stance_out[h_key] = {
            "horizon_days": int(h),
            "lender": {
                "conservative": round(lender_cons, 4),
                "balanced": round(lender_bal, 4),
                "r_star": round(r_star, 4),
                "aggressive": round(lender_agg, 4),
                "unadjusted_r_star": round(unadj_r_star, 4),
            },
            "borrower": {
                "bid_low": round(bid_low, 4),
                "bid_mid": round(bid_mid, 4),
                "bid_high": round(bid_high, 4),
                "market_vwap_ref": _safe_float(market_vwap_ref, 4),
            },
            "overlap": {
                "overlap_low": overlap_low,
                "overlap_high": overlap_high,
                "overlap_width": overlap_width,
                "equilibrium_rate": round(eq_rate, 4),
                "clearing_prob_at_r_star": round(clearing_prob, 4),
            },
            "curve": curve,
        }
    return stance_out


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
    rate_haircut: float = 1.0,
) -> dict[str, Any]:
    """Run end-to-end live inference for a single Taiwan stock/ETF symbol.

    Returns a structured dictionary with:
    - available: bool (False when missing data, non-SBL-active, or model error)
    - status: 'ok' | 'partial' | 'unavailable' | 'error'
    - reason: explicit status prompt when unavailable/partial/error (never silent degradation)
    - rate_haircut: applied conservative multiplier clamped to [0.50, 1.00]
    - horizons: {'1', '3', '5', '20'} recommended rates, expected returns, and strategies
    - quantile_strategies: {'conservative', 'balanced', 'aggressive'} across horizons
    - model_version, inference_at, as_of_date, source, market_summary
    """
    inference_at = datetime.now(timezone.utc).isoformat()
    pipeline_cfg = cfg or PipelineConfig()

    try:
        raw_haircut = float(rate_haircut)
    except (TypeError, ValueError):
        return {
            "symbol": str(symbol),
            "available": False,
            "status": "error",
            "reason": f"無效的利率折扣參數 rate_haircut={rate_haircut!r}（必須為數值，建議範圍 0.50–1.00）",
            "horizons": {},
            "quantile_strategies": {},
            "model_version": None,
            "inference_at": inference_at,
            "source": {"sbl": "none", "price": "none", "margin": "none"},
        }
    if not math.isfinite(raw_haircut):
        return {
            "symbol": str(symbol),
            "available": False,
            "status": "error",
            "reason": f"無效的利率折扣參數 rate_haircut={rate_haircut!r}（必須為有限數值）",
            "horizons": {},
            "quantile_strategies": {},
            "model_version": None,
            "inference_at": inference_at,
            "source": {"sbl": "none", "price": "none", "margin": "none"},
        }
    haircut = float(np.clip(raw_haircut, RATE_HAIRCUT_MIN, RATE_HAIRCUT_MAX))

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
    best_lb_map: dict[int, int] = models.get("best_lookback_per_horizon") or DEFAULT_BEST_LOOKBACK_PER_HORIZON
    hazard_pipeline: FillProbabilityPipeline = models["hazard_pipeline"]
    x_hazard = _build_hazard_feature_vector(hazard_pipeline, latest_row)
    cost_model = OpportunityCostModel(annual_rate_pct=opportunity_cost_annual_pct)
    er_model = _FeatureConditionedExpectedReturn(hazard_pipeline, x_hazard, cost_model=cost_model)

    horizons_out: dict[str, dict[str, Any]] = {}
    quantile_strategies_out: dict[str, dict[str, Any]] = {
        name: {"label": STRATEGY_LABELS[name], "quantile": float(q), "by_horizon": {}}
        for name, q in DEFAULT_QUANTILES.items()
    }

    for h in HORIZONS:
        pred_rate, used_lb = _predict_phase2_rate(
            phase2_bundle,
            latest_row,
            h,
            best_lookback_map=best_lb_map,
        )
        opt = optimize_r(er_model, h, rate_min=RATE_MIN_PCT, rate_max=RATE_MAX_PCT)
        strats: dict[str, QuantileStrategy] = build_quantile_strategies(
            er_model, h, quantiles=DEFAULT_QUANTILES, rate_min=RATE_MIN_PCT, rate_max=RATE_MAX_PCT
        )

        unadjusted_r_star = float(opt.r_star)
        if haircut < 1.0:
            adj_r_star = float(np.clip(unadjusted_r_star * haircut, RATE_MIN_PCT, RATE_MAX_PCT))
            adj_opt_er = er_model.expected_return(adj_r_star, h)
            opt_rate_out = adj_r_star
            opt_er_out = float(adj_opt_er.expected_return)
            opt_fill_out = float(adj_opt_er.fill_probability)
        else:
            opt_rate_out = unadjusted_r_star
            opt_er_out = float(opt.expected_return_max)
            opt_fill_out = float(er_model.expected_return(unadjusted_r_star, h).fill_probability)

        strat_payload: dict[str, dict[str, Any]] = {}
        for sname, sobj in strats.items():
            if haircut < 1.0:
                adj_r = float(np.clip(float(sobj.r_recommended) * haircut, RATE_MIN_PCT, RATE_MAX_PCT))
                adj_er = er_model.expected_return(adj_r, h)
                rec_rate = adj_r
                fill_rate = float(adj_er.fill_probability)
                exp_ret = float(adj_er.expected_return)
            else:
                rec_rate = float(sobj.r_recommended)
                fill_rate = float(sobj.expected_fill_rate)
                exp_ret = float(sobj.expected_return)

            item = {
                "name": sname,
                "label": STRATEGY_LABELS[sname],
                "quantile": round(float(sobj.quantile), 4),
                "recommended_rate_pct": round(rec_rate, 4),
                "expected_fill_rate": round(fill_rate, 4),
                "expected_return": round(exp_ret, 4),
            }
            strat_payload[sname] = item
            quantile_strategies_out[sname]["by_horizon"][str(h)] = item

        horizons_out[str(h)] = {
            "horizon_days": int(h),
            "predicted_rate_pct": _safe_float(pred_rate, 4),
            "model_lookback_days": used_lb,
            "optimal_rate_pct": round(opt_rate_out, 4),
            "optimal_fill_rate": round(opt_fill_out, 4),
            "unadjusted_r_star": round(unadjusted_r_star, 4),
            "rate_haircut": round(haircut, 4),
            "expected_return_max": round(opt_er_out, 4),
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

    # Detect SBL staleness or coverage gap (> 5 business days behind as_of_date or today in live mode).
    sbl_valid_mask = pd.to_numeric(sbl["vwap_rate"], errors="coerce").notna()
    sbl_valid_dates = pd.to_datetime(sbl.loc[sbl_valid_mask, "trade_date"], errors="coerce").dropna()
    if not sbl_valid_dates.empty:
        sbl_max_str = sbl_valid_dates.max().strftime("%Y-%m-%d")
        gap_asof = (
            max(0, len(pd.bdate_range(sbl_max_str, as_of_date)) - 1)
            if as_of_date and sbl_max_str <= as_of_date
            else 0
        )
        gap_today = (
            max(0, len(pd.bdate_range(sbl_max_str, date.today().isoformat())) - 1)
            if use_live_fetch and sbl_max_str <= date.today().isoformat()
            else 0
        )
        staleness_bdays = max(gap_asof, gap_today)
        if staleness_bdays > SBL_STALENESS_MAX_BDAYS:
            stale_msg = f"借券資料滯後 {staleness_bdays} 個交易日（最新借券日 {sbl_max_str}）"
            partial_reasons.append(stale_msg)
            warnings.append(stale_msg)

    status = "partial" if partial_reasons else "ok"
    reason = "；".join(partial_reasons) if partial_reasons else None

    raw_latest_vol20 = (
        latest_row["realized_vol_ann_20d"].iloc[0]
        if "realized_vol_ann_20d" in latest_row.columns
        else None
    )
    latest_vol20_pct = (
        _safe_float(float(raw_latest_vol20) * 100.0, 2)
        if raw_latest_vol20 is not None and pd.notna(raw_latest_vol20) and math.isfinite(float(raw_latest_vol20))
        else None
    )
    last_valid_vwap = _safe_float(latest_row["last_valid_vwap_rate"].iloc[0], 4)

    market_summary = {
        "as_of_date": as_of_date,
        "latest_close": _safe_float(latest_row["close"].iloc[0], 2) if "close" in latest_row.columns else None,
        "volatility_20d_pct": latest_vol20_pct,
        "last_valid_vwap_rate": last_valid_vwap,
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

    history_1y = _build_history_1y(feat_df, as_of_date, max_days=252)
    stance_overlap = _build_stance_overlap(
        hazard_pipeline=hazard_pipeline,
        x_hazard=x_hazard,
        cost_model=cost_model,
        er_model=er_model,
        horizons_out=horizons_out,
        market_vwap_ref=last_valid_vwap,
    )

    return {
        "symbol": norm_symbol,
        "available": True,
        "status": status,
        "reason": reason,
        "warnings": warnings,
        "as_of_date": as_of_date,
        "rate_haircut": round(haircut, 4),
        "horizons": horizons_out,
        "quantile_strategies": quantile_strategies_out,
        "history_1y": history_1y,
        "stance_overlap": stance_overlap,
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
