"""OHLCV data invariants.

Validators for downloaded price data. Every fetch and every cache load runs
through `validate_ohlcv` so a corrupt or drifted cache surfaces immediately
rather than propagating into features.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


class InvariantError(AssertionError):
    """Raised when OHLCV data fails a mandatory invariant."""


def validate_ohlcv(df: pd.DataFrame, *, ticker: str | None = None) -> None:
    """Assert OHLCV invariants. Raises InvariantError on the first violation.

    Empty frames are permitted (vacuously valid) — the caller decides whether
    an empty response is an error for its context.
    """
    tag = f"[{ticker}] " if ticker else ""

    if df.empty:
        return

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InvariantError(f"{tag}missing OHLCV columns: {missing}")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise InvariantError(f"{tag}index must be DatetimeIndex, got {type(df.index).__name__}")

    nans = df[REQUIRED_COLUMNS].isna()
    if nans.any().any():
        offenders = df.index[nans.any(axis=1)].tolist()
        raise InvariantError(f"{tag}NaN in OHLCV at {offenders[:5]} (total {len(offenders)})")

    if not df.index.is_monotonic_increasing:
        raise InvariantError(f"{tag}dates not monotonic increasing")

    if df.index.has_duplicates:
        dups = df.index[df.index.duplicated()].tolist()
        raise InvariantError(f"{tag}duplicate dates: {dups[:5]}")

    today = pd.Timestamp(date.today())
    if df.index.max() > today:
        raise InvariantError(f"{tag}dates in the future: {df.index.max()}")
