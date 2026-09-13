"""Normalise the fja05680/sp500 source schema to our universe schema.

The upstream `sp500_ticker_start_end.csv` uses `(ticker, start_date,
end_date)`; our `configs/universe.csv` uses `(ticker, in_date, out_date)`.
Beyond the rename this transform also clips membership intervals to a
requested window, which makes the on-disk universe file a self-contained
description of "tickers investable during the study period" rather than
carrying the full 1996-onwards history.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

SOURCE_COLUMNS = ["ticker", "start_date", "end_date"]
TARGET_COLUMNS = ["ticker", "in_date", "out_date"]


def normalise_sp500_source(
    raw: pd.DataFrame,
    window_start: date,
    window_end: date,
) -> pd.DataFrame:
    """Convert raw source rows to our schema, clipped to [window_start, window_end].

    Rules
    -----
    - Rows whose lifetime is entirely outside the window are dropped.
    - `in_date` is clipped up to `window_start` (a ticker that joined in
      2000 with a 2015+ window has `in_date = 2015-01-01`).
    - `out_date` is clipped down to `window_end` only for closed rows;
      still-in-index rows keep an empty `out_date`.
    - Multiple rows per ticker (re-entries) are preserved individually.
    """
    if window_start > window_end:
        raise ValueError(f"window_start ({window_start}) > window_end ({window_end})")

    missing = [c for c in SOURCE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns in source: {missing}")

    df = raw[SOURCE_COLUMNS].copy()
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["end_date"] = pd.to_datetime(
        df["end_date"].replace("", pd.NA), errors="coerce"
    )

    ws = pd.Timestamp(window_start)
    we = pd.Timestamp(window_end)

    starts_after_window = df["start_date"] > we
    ends_before_window = df["end_date"].notna() & (df["end_date"] < ws)
    df = df.loc[~(starts_after_window | ends_before_window)].copy()

    df["in_date"] = df["start_date"].clip(lower=ws)
    df["out_date"] = df["end_date"].where(
        df["end_date"].isna(), df["end_date"].clip(upper=we)
    )

    df = df.sort_values(["ticker", "in_date"], ignore_index=True)
    return df[TARGET_COLUMNS]
