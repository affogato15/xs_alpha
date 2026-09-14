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

Fetch path
----------
The default fetcher is `_yfinance_fetch_batch`, which pulls all uncached
tickers in a single `yf.download(list, ...)` call and splits the result per
ticker. For 500 names this is ~2 min vs ~30 min sequential. Tests inject a
custom batch fetcher (`fetcher=fake_batch_fetcher`).

Delisting handling: trailing (and leading) all-NaN rows are trimmed from
each ticker's slice of the batch response before caching, so a name that
stopped trading mid-window passes invariants on the truncated series.
Tickers that return no data at all (typos, very-old names not in yfinance)
are cached as empty frames with a WARNING log.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import yfinance as yf

from src.data.invariants import REQUIRED_COLUMNS, validate_ohlcv
from src.settings import BASE_DIR

OHLCV_DIR = BASE_DIR / "data" / "ohlcv"

Fetcher = Callable[[list[str], date, date], dict[str, pd.DataFrame]]

log = logging.getLogger(__name__)


# ---------- yfinance default fetcher (batch) -----------------------------


def _yfinance_fetch_batch(
    tickers: list[str], start: date, end: date
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV for many tickers in one yf.download call.

    Returns a dict `ticker → DataFrame`. Tickers that returned no data get
    an empty frame with a WARNING logged.
    """
    if not tickers:
        return {}

    raw = yf.download(
        tickers,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        actions=False,
        group_by="ticker",
        threads=True,
    )

    result: dict[str, pd.DataFrame] = {}
    for t in tickers:
        result[t] = _extract_one(raw, t)
    return result


def _extract_one(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Pull one ticker's OHLCV out of a batched yf.download response."""
    if raw is None or raw.empty:
        log.warning("yfinance returned no data for %s (empty batch response)", ticker)
        return _empty_ohlcv()

    if isinstance(raw.columns, pd.MultiIndex):
        top_level = raw.columns.get_level_values(0).unique()
        if ticker in top_level:
            df = raw[ticker].copy()
        elif ticker in raw.columns.get_level_values(-1).unique():
            df = raw.xs(ticker, axis=1, level=-1).copy()
        else:
            log.warning("yfinance returned no data for %s", ticker)
            return _empty_ohlcv()
    else:
        df = raw.copy()

    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        log.warning("yfinance returned partial columns for %s: missing %s", ticker, missing)
        return _empty_ohlcv()

    df = df[REQUIRED_COLUMNS]
    df.index = pd.DatetimeIndex(df.index).normalize()
    df.index.name = "date"

    df = _drop_all_nan_rows(df, ticker=ticker)
    if df.empty:
        log.warning("yfinance returned only NaN rows for %s", ticker)
    return df


def _empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(
        columns=REQUIRED_COLUMNS,
        index=pd.DatetimeIndex([], name="date"),
    )


def _drop_all_nan_rows(df: pd.DataFrame, *, ticker: str) -> pd.DataFrame:
    """Drop rows where every OHLCV column is NaN.

    Two distinct sources of all-NaN rows in yfinance responses:

    - **Edge NaN** (leading/trailing): the ticker didn't exist yet at
      `start` or has been delisted before `end`. Dropping restricts the
      series to the actual trading range.
    - **Middle NaN**: yfinance occasionally has isolated gap days for
      individual tickers (e.g. suspensions, rename days, data-vendor
      errors). We drop these rather than fail the invariant on the ~1-in-
      3000 rate at which they happen, but we WARN so the count is visible.

    Rows with *partial* NaN (some columns filled, others not) are left
    intact and will still fail `validate_ohlcv` downstream — that shape of
    row indicates a genuine data-quality problem worth investigating.
    """
    if df.empty:
        return df
    all_nan = df[REQUIRED_COLUMNS].isna().all(axis=1)
    if not all_nan.any():
        return df
    valid = ~all_nan
    if not valid.any():
        return _empty_ohlcv()
    first = valid.idxmax()
    last = valid[::-1].idxmax()
    middle_gaps = int(all_nan.loc[first:last].sum())
    if middle_gaps > 0:
        log.warning(
            "%s: dropping %d middle-of-history NaN row(s)", ticker, middle_gaps
        )
    return df.loc[valid]


# ---------- Cache management ----------------------------------------------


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
    path = _cache_path(ticker)
    if not path.exists() or path.stat().st_size == 0:
        return _empty_ohlcv()
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "date"
    return df


def _write_cache(ticker: str, df: pd.DataFrame, start: date, end: date) -> None:
    OHLCV_DIR.mkdir(parents=True, exist_ok=True)
    if df.empty:
        _cache_path(ticker).write_bytes(b"")
    else:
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


# ---------- Public API ----------------------------------------------------


def get_ohlcv(
    tickers: list[str],
    start: date,
    end: date,
    fetcher: Fetcher | None = None,
) -> pd.DataFrame:
    """Return long-format OHLCV for `tickers` over the inclusive window `[start, end]`.

    Columns: `date, ticker, open, high, low, close, volume`. Sorted by
    `(ticker, date)`. Tickers that returned no data are silently excluded
    from the output (WARNING already logged during fetch).
    """
    if start > end:
        raise ValueError(f"start ({start}) must be <= end ({end})")

    fetch = fetcher if fetcher is not None else _yfinance_fetch_batch

    tickers = list(tickers)
    to_fetch = [t for t in tickers if not _covers(t, start, end)]
    if to_fetch:
        fetched = fetch(to_fetch, start, end)
        for ticker in to_fetch:
            df = fetched.get(ticker, _empty_ohlcv())
            validate_ohlcv(df, ticker=ticker)
            _write_cache(ticker, df, start, end)

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        df = _load_cache(ticker)
        validate_ohlcv(df, ticker=ticker)
        if df.empty:
            continue
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        window = df.loc[mask].copy()
        if window.empty:
            continue
        window["ticker"] = ticker
        frames.append(window.reset_index())

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", *REQUIRED_COLUMNS])

    out = pd.concat(frames, ignore_index=True)
    return out[["date", "ticker", *REQUIRED_COLUMNS]].sort_values(
        ["ticker", "date"], ignore_index=True
    )
