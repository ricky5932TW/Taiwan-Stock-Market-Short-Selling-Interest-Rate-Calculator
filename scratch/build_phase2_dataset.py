"""Build a real Phase 2 modeling dataset from live TWSE batch SBL + Yahoo/FinMind.

Strategy (no fabrication):
1. One-shot TWSE 3-year SBL batch download via fetch_sbl_range_twse (JSON), cached atomically.
2. Pick the top-N most SBL-active symbols from that real data.
3. Fetch Yahoo OHLCV + FinMind stock/market margin for those symbols (real APIs, cached).
4. Run the offline full pipeline to produce features_targets.parquet + walk_forward_splits.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from sbl_calc.config import PipelineConfig
from sbl_calc.data.sbl_fetcher import fetch_sbl_range_twse
from sbl_calc.pipeline import run_full_pipeline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-12-01")
    ap.add_argument("--end", default="2025-11-30")
    ap.add_argument("--top-symbols", type=int, default=40)
    ap.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--raw-cache-dir", type=Path, default=Path("data/raw"))
    args = ap.parse_args(argv)

    cfg = PipelineConfig(raw_cache_dir=args.raw_cache_dir, processed_dir=args.output_dir)

    print(f"[1] TWSE batch SBL download {args.start}..{args.end}")
    sbl_df = fetch_sbl_range_twse(args.start, args.end, cfg.raw_cache_dir, delay_sec=0.35)
    print(f"    rows={len(sbl_df)} dates={sbl_df['trade_date'].nunique()} symbols={sbl_df['symbol'].nunique()}")
    if sbl_df.empty:
        print("ERROR: empty SBL batch", file=sys.stderr)
        return 1

    # Top-N most active symbols by row count (real data only).
    top = (
        sbl_df.groupby("symbol")["trade_date"]
        .nunique()
        .sort_values(ascending=False)
        .head(args.top_symbols)
        .index.tolist()
    )
    print(f"[2] top {len(top)} symbols: {top}")

    # Persist the raw batch for traceability.
    batch_path = cfg.raw_cache_dir / "sbl" / "twse" / f"batch_{args.start}_{args.end}.parquet"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    sbl_df.to_parquet(batch_path, index=False)
    print(f"    batch parquet -> {batch_path}")

    print(f"[3] full pipeline (offline after fetch) symbols={len(top)}")
    summary = run_full_pipeline(
        args.start,
        args.end,
        cfg,
        symbols=top,
        split_mode="expanding",
        offline_cache_only=False,
    )
    print("[4] dataset schema summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())