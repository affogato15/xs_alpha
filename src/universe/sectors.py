"""GICS sector mapping loaded from a frozen Wikipedia snapshot.

Sector composition of the S&P 500 changes very slowly (a ticker moves
sectors perhaps once every few years, indexwide). For Phase 3 we treat
the current mapping as approximately-PIT for the whole 2015-2026 window.
Tickers that were in the index historically but are no longer members
(and thus not on the current Wikipedia page) map to `UNKNOWN_SECTOR`;
downstream sector-neutral transforms fall back to universe-wide
normalisation for those names.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.settings import CONFIGS_DIR

SECTORS_CSV = CONFIGS_DIR / "sp500_sectors.csv"
UNKNOWN_SECTOR = "Unknown"


@lru_cache(maxsize=1)
def _load_sector_df() -> pd.DataFrame:
    df = pd.read_csv(SECTORS_CSV, comment="#", dtype=str)
    return df


def load_sector_map() -> dict[str, str]:
    """Return `{ticker: gics_sector}` for tickers in the frozen snapshot.

    Callers use `.get(ticker, UNKNOWN_SECTOR)` (or the `sector_of` helper
    below) to resolve tickers not present in the map.
    """
    df = _load_sector_df()
    return dict(zip(df["ticker"], df["gics_sector"]))


def sector_of(ticker: str) -> str:
    """GICS sector for a ticker, falling back to `UNKNOWN_SECTOR`."""
    return load_sector_map().get(ticker, UNKNOWN_SECTOR)


def all_sectors() -> list[str]:
    """Sorted list of all distinct sectors present in the snapshot."""
    return sorted(set(load_sector_map().values()))
