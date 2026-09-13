"""Build configs/universe.csv from the frozen fja05680/sp500 source snapshot.

Reads `configs/sp500_ticker_start_end.csv`, normalises to our schema, clips
to the study window, and overwrites `configs/universe.csv`.

The window end is fixed to `date.today()` at build time. Rebuild this file
when advancing the study window or after refreshing the source snapshot.

Usage: `uv run python scripts/build_universe_csv.py`
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from src.universe.pit_source import normalise_sp500_source

BASE = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = BASE / "configs" / "sp500_ticker_start_end.csv"
DEFAULT_OUT = BASE / "configs" / "universe.csv"
DEFAULT_WINDOW_START = date(2015, 1, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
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
    args = parser.parse_args(argv)

    window_end = args.window_end or date.today()

    raw = pd.read_csv(
        args.source,
        comment="#",
        dtype={"ticker": str, "start_date": str, "end_date": str},
        keep_default_na=False,
    )
    print(f"loaded {len(raw)} raw rows from {args.source.name}")

    normalised = normalise_sp500_source(raw, args.window_start, window_end)
    n_rows = len(normalised)
    n_tickers = normalised["ticker"].nunique()
    n_open = int(normalised["out_date"].isna().sum())
    print(
        f"normalised {n_rows} rows / {n_tickers} unique tickers "
        f"(still-in-index: {n_open}) for window {args.window_start} → {window_end}"
    )

    header = (
        f"# xs_alpha PIT universe — S&P 500 members active in "
        f"[{args.window_start}, {window_end}]\n"
        f"# source: {args.source.name} (fja05680/sp500 snapshot)\n"
        f"# built: {date.today().isoformat()} by scripts/build_universe_csv.py\n"
        f"# schema: ticker, in_date, out_date (empty out_date = still investable)\n"
    )
    csv_body = normalised.to_csv(index=False, date_format="%Y-%m-%d")
    args.out.write_text(header + csv_body)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
