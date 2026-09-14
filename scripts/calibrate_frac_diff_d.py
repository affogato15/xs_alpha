"""Calibrate the per-ticker minimum fractional-differentiation order `d`.

For each ticker in the PIT universe union, find the smallest `d ∈ (0, 1)`
at which the ADF test rejects unit root on frac-diff of log(price).
Result is frozen at `configs/frac_diff_d.json` so 3.E and 3.F can build
the feature matrix without paying the ADF cost every run.

Runtime: ~13-20 minutes on the full universe (700+ tickers × 19 grid
points, each an ADF fit). Rerun only when the universe changes.

Usage: ``uv run python scripts/calibrate_frac_diff_d.py``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks.suite import long_to_wide_close
from src.data.ohlcv import get_ohlcv
from src.features.frac_diff import calibrate_min_d
from src.universe.pit import universe_union

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "configs" / "frac_diff_d.json"
D_GRID = np.arange(0.05, 0.96, 0.05)
ALPHA = 0.05


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--start", type=lambda s: date.fromisoformat(s),
                        default=date(2015, 1, 1))
    parser.add_argument("--end", type=lambda s: date.fromisoformat(s), default=None)
    args = parser.parse_args(argv)
    end = args.end or date.today()

    tickers = universe_union(args.start, end)
    print(f"Fetching OHLCV for {len(tickers)} tickers ...")
    long_df = get_ohlcv(tickers, args.start, end)
    prices = long_to_wide_close(long_df)
    log_prices = np.log(prices)

    print(f"Calibrating min d on log-price for {len(prices.columns)} tickers ...")
    print(f"  d_grid: {D_GRID.min():.2f} → {D_GRID.max():.2f} step {D_GRID[1]-D_GRID[0]:.2f}")
    print(f"  ADF alpha: {ALPHA}")

    d_per_ticker: dict[str, float] = {}
    t0 = time.time()
    for i, ticker in enumerate(log_prices.columns):
        series = log_prices[ticker].dropna()
        if len(series) < 200:
            continue
        try:
            d = calibrate_min_d(series, alpha=ALPHA, d_grid=D_GRID)
        except Exception as e:
            print(f"  [{i+1}/{len(prices.columns)}] {ticker}: SKIP ({e})")
            continue
        d_per_ticker[ticker] = float(d)
        if (i + 1) % 50 == 0 or i + 1 == len(prices.columns):
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(prices.columns) - i - 1)
            print(f"  [{i+1}/{len(prices.columns)}] elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    payload = {
        "generated_on": date.today().isoformat(),
        "window_start": args.start.isoformat(),
        "window_end": end.isoformat(),
        "d_grid": D_GRID.tolist(),
        "adf_alpha": ALPHA,
        "n_tickers": len(d_per_ticker),
        "d_per_ticker": d_per_ticker,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {args.out.name} — {len(d_per_ticker)} tickers")
    print(f"d distribution: median={np.median(list(d_per_ticker.values())):.2f}, "
          f"min={min(d_per_ticker.values()):.2f}, max={max(d_per_ticker.values()):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
