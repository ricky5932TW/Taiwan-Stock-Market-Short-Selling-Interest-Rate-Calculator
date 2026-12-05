"""Live smoke for fetch_sbl_range_twse: one request, multi-day TWSE SBL with rates."""

from __future__ import annotations

import tempfile
from pathlib import Path

from sbl_calc.data.sbl_fetcher import fetch_sbl_range_twse


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = Path(tmp) / "raw"
        df = fetch_sbl_range_twse(
            "2025-01-01",
            "2025-01-31",
            cache_dir,
            delay_sec=0.35,
            response_format="json",
        )
        print(f"rows={len(df)}")
        if not df.empty:
            dates = sorted(df["trade_date"].astype(str).unique())
            print(f"distinct_trade_dates={len(dates)}")
            print(f"date_min={dates[0]} date_max={dates[-1]}")
            print(f"symbols={df['symbol'].nunique()}")
            print(f"markets={sorted(df['market'].unique().tolist())}")
            print(f"rate_pct_min={df['rate_pct'].min()} rate_pct_max={df['rate_pct'].max()}")
            print("sample_rows:")
            print(df.head(5).to_string(index=False))
            cache_files = list((cache_dir / "sbl" / "twse").glob("range_*.json"))
            print(f"cache_files={[c.name for c in cache_files]}")


if __name__ == "__main__":
    main()