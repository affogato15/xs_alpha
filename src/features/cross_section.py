"""Cross-sectional (per-date) normalisers for feature matrices.

Rank and z-score transforms operate along the ticker axis (`axis=1`) so
that on each date every ticker gets a value relative to its peers on the
same date. This removes cross-date scale drift and lets a cross-sectional
model compare tickers as if the date were fixed.
"""

from __future__ import annotations

import pandas as pd


def cross_sectional_rank(feature: pd.DataFrame) -> pd.DataFrame:
    """Per-date percentile rank in [0, 1] across all tickers with a value.

    NaN values are left as NaN (they do not count in the ranking).
    """
    return feature.rank(axis=1, pct=True)


def cross_sectional_zscore(feature: pd.DataFrame) -> pd.DataFrame:
    """Per-date z-score across tickers: (x - mean) / std.

    NaN values are left as NaN. Rows where fewer than 2 tickers have a
    non-NaN value produce NaN (std undefined).
    """
    m = feature.mean(axis=1, skipna=True)
    s = feature.std(axis=1, skipna=True, ddof=1)
    return feature.sub(m, axis=0).div(s, axis=0)
