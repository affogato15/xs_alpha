"""Bulk-warm the OHLCV cache for the full PIT universe.

Computes the union of tickers active across the study window, then makes a
single `get_ohlcv` call so the internal batched `yf.download` fills the cache
in one go. On a 500-name universe over 12 years this takes ~2 minutes vs
~30 minutes if fetches happened per-ticker.

Rerun after refreshing the universe (`scripts/build_universe_csv.py`) or when
extending the study window forward.

Usage: `uv run python scripts/warmup_universe.py`
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date

import pandas as pd

from src.data.ohlcv import get_ohlcv
from src.universe.pit import _load_membership_from_csv

DEFAULT_WINDOW_START = date(2015, 1, 1)


def resolve_universe_union(window_start: date, window_end: date) -> list[str]:
    """Union of tickers active anywhere in [window_start, window_end]."""
    df = _load_membership_from_csv().copy()
    df["in_date"] = df["in_date"].fillna(pd.Timestamp("1900-01-01"))
    df["out_date"] = df["out_date"].fillna(pd.Timestamp("2100-01-01"))
    ws, we = pd.Timestamp(window_start), pd.Timestamp(window_end)
    active_at_any_point = (df["in_date"] <= we) & (df["out_date"] >= ws)
    return sorted(df.loc[active_at_any_point, "ticker"].unique().tolist())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window-start",
        type=lambda s: date.fromisoformat(s),
        default=DEFAULT_WINDOW_START,
    )
    parser.add_argument(
        "--window-end",
        type=lambda s: date.fromisoformat(s),
        default=None,
        help="Defaults to today.",
    )
    parser.add_argument("--include-spy", action="store_true", default=True,
                        help="Also warm SPY (used by benchmarks). Default: on.")
    args = parser.parse_args(argv)

    window_end = args.window_end or date.today()

    tickers = resolve_universe_union(args.window_start, window_end)
    if args.include_spy and "SPY" not in tickers:
        tickers = tickers + ["SPY"]

    print(f"Warming {len(tickers)} tickers over {args.window_start} → {window_end}")
    print(f"  (universe union across window + SPY benchmark)")
    t0 = time.time()

    df = get_ohlcv(tickers, args.window_start, window_end)

    elapsed = time.time() - t0
    n_tickers_with_data = df["ticker"].nunique()
    print(f"Done in {elapsed:.1f}s")
    print(f"  {len(df):,} rows across {n_tickers_with_data} tickers with data")
    print(f"  {len(tickers) - n_tickers_with_data} tickers returned no data (cached empty)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
