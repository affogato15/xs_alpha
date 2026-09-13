"""OHLCV ingestion with on-disk parquet cache.

Convention
----------
Prices are pulled from yfinance with `auto_adjust=True`, so `open/high/low/close`
are already split- and dividend-adjusted and `volume` is split-adjusted. Log
returns are the responsibility of downstream feature code — they are trivially
`log(close_t / close_{t-1})` and are deliberately NOT cached, so any future
change to the adjustment convention invalidates one place instead of many.

Cache layout
------------
Per ticker:
- `data/ohlcv/{TICKER}.parquet`     — the OHLCV frame
- `data/ohlcv/{TICKER}.meta.json`   — `{start, end}` of the fetched window

The sidecar is needed because the data itself does not carry weekends and
holidays, so we cannot infer the fetch window from `df.index.min/max`. A cache
is used iff its recorded `[start, end]` covers the requested range; otherwise
the full range is re-fetched and both files overwritten.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import yfinance as yf

from src.data.invariants import REQUIRED_COLUMNS, validate_ohlcv
from src.settings import BASE_DIR

OHLCV_DIR = BASE_DIR / "data" / "ohlcv"

Fetcher = Callable[[str, date, date], pd.DataFrame]


def _yfinance_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        actions=False,
    )
    if df.empty:
        return pd.DataFrame(
            columns=REQUIRED_COLUMNS,
            index=pd.DatetimeIndex([], name="date"),
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[REQUIRED_COLUMNS]
    df.index = pd.DatetimeIndex(df.index).normalize()
    df.index.name = "date"
    return df


def _cache_path(ticker: str) -> Path:
    return OHLCV_DIR / f"{ticker}.parquet"


def _meta_path(ticker: str) -> Path:
    return OHLCV_DIR / f"{ticker}.meta.json"


def _load_cache_range(ticker: str) -> tuple[date, date] | None:
    meta = _meta_path(ticker)
    if not meta.exists():
        return None
    d = json.loads(meta.read_text())
    return date.fromisoformat(d["start"]), date.fromisoformat(d["end"])


def _load_cache(ticker: str) -> pd.DataFrame:
    df = pd.read_parquet(_cache_path(ticker))
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "date"
    return df


def _write_cache(ticker: str, df: pd.DataFrame, start: date, end: date) -> None:
    OHLCV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_cache_path(ticker))
    _meta_path(ticker).write_text(
        json.dumps({"start": start.isoformat(), "end": end.isoformat()})
    )


def _covers(ticker: str, start: date, end: date) -> bool:
    r = _load_cache_range(ticker)
    if r is None:
        return False
    cs, ce = r
    return cs <= start and ce >= end


def get_ohlcv(
    tickers: Iterable[str],
    start: date,
    end: date,
    fetcher: Fetcher | None = None,
) -> pd.DataFrame:
    """Return long-format OHLCV for `tickers` over the inclusive window `[start, end]`.

    Columns: `date, ticker, open, high, low, close, volume`. Sorted by
    `(ticker, date)`. Invariants are validated on every source (cache or fetch).
    """
    if start > end:
        raise ValueError(f"start ({start}) must be <= end ({end})")

    if fetcher is None:
        fetcher = _yfinance_fetch

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        if _covers(ticker, start, end):
            df = _load_cache(ticker)
        else:
            df = fetcher(ticker, start, end)
            validate_ohlcv(df, ticker=ticker)
            _write_cache(ticker, df, start, end)

        validate_ohlcv(df, ticker=ticker)

        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        window = df.loc[mask].copy()
        window["ticker"] = ticker
        frames.append(window.reset_index())

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", *REQUIRED_COLUMNS])

    out = pd.concat(frames, ignore_index=True)
    return out[["date", "ticker", *REQUIRED_COLUMNS]].sort_values(
        ["ticker", "date"], ignore_index=True
    )
