"""Fetch the current S&P 500 constituents table from Wikipedia and freeze
the ticker → GICS sector mapping as configs/sp500_sectors.csv.

Sector membership changes rarely enough that this current-snapshot
mapping is treated as approximately-PIT for the 2015-2026 window (the
Phase 3 simplification documented in docs/phase3.md).

Rerun only when advancing to a new phase where recent additions to the
index have created new sector entries.

Usage: ``uv run python scripts/fetch_sp500_sectors.py``
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "configs" / "sp500_sectors.csv"


def fetch_current_constituents(url: str = WIKI_URL) -> pd.DataFrame:
    """Return the current S&P 500 constituents table with sector columns."""
    tables = pd.read_html(
        url,
        storage_options={"User-Agent": "xs_alpha research project"},
    )
    if not tables:
        raise RuntimeError(f"no tables found at {url}")
    df = tables[0]

    required = {"Symbol", "GICS Sector", "GICS Sub-Industry"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"expected columns missing from Wikipedia table: {missing}")

    out = df[["Symbol", "GICS Sector", "GICS Sub-Industry"]].copy()
    out.columns = ["ticker", "gics_sector", "gics_sub_industry"]
    out["ticker"] = out["ticker"].str.strip()
    return out


def write_frozen_sectors(df: pd.DataFrame, out_path: Path, fetched_on: date) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# xs_alpha S&P 500 sector snapshot from {WIKI_URL}\n"
        f"# fetched: {fetched_on.isoformat()}\n"
        f"# schema: ticker, gics_sector, gics_sub_industry\n"
    )
    out_path.write_text(header + df.to_csv(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=WIKI_URL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    print(f"Fetching {args.url} ...")
    df = fetch_current_constituents(args.url)
    n = len(df)
    n_sectors = df["gics_sector"].nunique()
    print(f"  {n} rows, {n_sectors} unique GICS sectors")
    write_frozen_sectors(df, args.out, fetched_on=date.today())
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
