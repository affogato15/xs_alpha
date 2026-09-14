"""Per-date per-sector rank and z-score transforms.

Given a wide `(date × ticker)` feature matrix and a `{ticker → sector}`
map, produce a transform where each cell reflects the ticker's position
*within its sector on that date*, not against the whole universe. Removes
common sector-level factor exposure and leaves intra-sector cross-
sectional signal, which is where most equity alpha lives on liquid US
large-caps.

Fallback logic:

- Tickers mapped to `UNKNOWN_SECTOR` (typically delistings not on the
  current Wikipedia sector snapshot) always get universe-wide rank.
- Real sectors that have fewer than `min_sector_size` non-NaN tickers
  on a specific date fall back to universe-wide rank for that (date,
  ticker) cell only. Small-sector normalisation is too noisy to be
  useful; universe fallback is at worst as informative as the raw
  `xs_rank` and never worse.
"""

from __future__ import annotations

import pandas as pd

from src.universe.sectors import UNKNOWN_SECTOR

DEFAULT_MIN_SECTOR_SIZE = 3


def _ticker_sectors(columns, sector_map: dict[str, str]) -> pd.Series:
    return pd.Series(
        [sector_map.get(t, UNKNOWN_SECTOR) for t in columns],
        index=list(columns),
        name="sector",
    )


def sector_neutral_rank(
    feature: pd.DataFrame,
    sector_map: dict[str, str],
    min_sector_size: int = DEFAULT_MIN_SECTOR_SIZE,
) -> pd.DataFrame:
    """Per-date per-sector percentile rank in [0, 1], with universe fallback."""
    sector_col = _ticker_sectors(feature.columns, sector_map)
    result = feature.rank(axis=1, pct=True)   # universe rank as default

    for sector, group in sector_col.groupby(sector_col):
        if sector == UNKNOWN_SECTOR:
            continue
        cols = group.index.tolist()
        chunk = feature[cols]
        sector_rank = chunk.rank(axis=1, pct=True)
        dense_rows = chunk.notna().sum(axis=1) >= min_sector_size
        if dense_rows.any():
            result.loc[dense_rows, cols] = sector_rank.loc[dense_rows, cols]
    return result


def sector_neutral_zscore(
    feature: pd.DataFrame,
    sector_map: dict[str, str],
    min_sector_size: int = DEFAULT_MIN_SECTOR_SIZE,
) -> pd.DataFrame:
    """Per-date per-sector z-score with universe-z-score fallback."""
    sector_col = _ticker_sectors(feature.columns, sector_map)

    # Universe z-score as default
    u_mean = feature.mean(axis=1, skipna=True)
    u_std = feature.std(axis=1, skipna=True, ddof=1)
    result = feature.sub(u_mean, axis=0).div(u_std, axis=0)

    for sector, group in sector_col.groupby(sector_col):
        if sector == UNKNOWN_SECTOR:
            continue
        cols = group.index.tolist()
        chunk = feature[cols]
        s_mean = chunk.mean(axis=1, skipna=True)
        s_std = chunk.std(axis=1, skipna=True, ddof=1)
        sector_z = chunk.sub(s_mean, axis=0).div(s_std, axis=0)
        dense_rows = chunk.notna().sum(axis=1) >= min_sector_size
        if dense_rows.any():
            result.loc[dense_rows, cols] = sector_z.loc[dense_rows, cols]
    return result
