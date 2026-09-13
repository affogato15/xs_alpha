"""Reference benchmarks for cross-sectional strategy evaluation.

All portfolio benchmarks are functions of a wide adjusted-close price matrix
(`date × ticker`) and return a `pd.Series` of daily simple returns. They are
pure computations — data fetching happens in the caller (or in `build_suite`).

Long-only monthly-rebalanced portfolios share `long_only_monthly` as their
kernel. Weights are formed at month-end from the supplied `score`, then
forward-filled to daily frequency and applied to the *next* day's return
(via `shift(1)`), so signals are not implicitly used on the same close they
were formed on.
"""

from __future__ import annotations

from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from src.data.ohlcv import Fetcher, get_ohlcv


# ---------- Helpers -------------------------------------------------------


def long_to_wide_close(long_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot get_ohlcv long-format to wide (date × ticker) adjusted-close."""
    return long_df.pivot(index="date", columns="ticker", values="close").sort_index()


def _daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None)


# ---------- Benchmarks ----------------------------------------------------


def equal_weight(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight daily return across all tickers with a valid observation."""
    r = _daily_returns(prices)
    return r.mean(axis=1, skipna=True)


def long_only_monthly(
    prices: pd.DataFrame,
    score: pd.DataFrame,
    *,
    top_frac: float = 0.1,
    ascending: bool = False,
) -> pd.Series:
    """Monthly-rebalanced equal-weight long-only portfolio.

    At each month-end, take the top (or bottom, if `ascending=True`) `top_frac`
    tickers by `score` and equal-weight them for the following month.
    """
    if not 0 < top_frac <= 1:
        raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")

    daily_r = _daily_returns(prices)
    monthly_score = score.groupby(pd.Grouper(freq="ME")).last()

    def _weights_row(row: pd.Series) -> pd.Series:
        valid = row.dropna()
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_frac))
        selected = valid.nsmallest(k) if ascending else valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[selected.index] = 1.0 / len(selected)
        return w

    monthly_weights = monthly_score.apply(_weights_row, axis=1)
    daily_weights = (
        monthly_weights.reindex(daily_r.index, method="ffill").shift(1)
    )
    port = (daily_weights * daily_r).sum(axis=1, skipna=True)
    # Mask out the pre-rebalance warmup where all weights are NaN.
    first_valid = daily_weights.notna().any(axis=1).idxmax() if daily_weights.notna().any().any() else None
    if first_valid is not None:
        port = port.loc[port.index >= first_valid]
    return port


def momentum_12_1(prices: pd.DataFrame, top_frac: float = 0.1) -> pd.Series:
    """Long-only top-`top_frac` by 12-1 month excess return, monthly rebalance."""
    score = prices.shift(21) / prices.shift(252) - 1
    return long_only_monthly(prices, score, top_frac=top_frac, ascending=False)


def low_vol(
    prices: pd.DataFrame,
    bottom_frac: float = 0.2,
    lookback: int = 60,
) -> pd.Series:
    """Long-only bottom-`bottom_frac` by trailing volatility, monthly rebalance."""
    daily_r = _daily_returns(prices)
    vol = daily_r.rolling(lookback).std()
    return long_only_monthly(prices, vol, top_frac=bottom_frac, ascending=True)


def naive_blend(benchmark_returns: list[pd.Series]) -> pd.Series:
    """Equal-weighted average of daily return series (per date, skipping NaN)."""
    if not benchmark_returns:
        raise ValueError("naive_blend requires at least one input series")
    return pd.concat(benchmark_returns, axis=1).mean(axis=1, skipna=True)


def spy(
    start: date,
    end: date,
    fetcher: Fetcher | None = None,
) -> pd.Series:
    """Daily simple returns of SPY over `[start, end]` (inclusive)."""
    df = get_ohlcv(["SPY"], start, end, fetcher=fetcher)
    if df.empty:
        raise ValueError("no SPY data available for the requested window")
    close = df.pivot(index="date", columns="ticker", values="close")["SPY"]
    return close.pct_change(fill_method=None)


def build_suite(
    tickers: list[str],
    start: date,
    end: date,
    *,
    fetcher: Fetcher | None = None,
) -> dict[str, pd.Series]:
    """Fetch data and compute all five benchmarks over `[start, end]`.

    Returns a dict with keys `spy`, `equal_weight`, `momentum_12_1`, `low_vol`,
    `naive_blend`.
    """
    long_df = get_ohlcv(tickers, start, end, fetcher=fetcher)
    prices = long_to_wide_close(long_df)

    ew = equal_weight(prices)
    mom = momentum_12_1(prices)
    lv = low_vol(prices)
    spy_r = spy(start, end, fetcher=fetcher)

    return {
        "spy": spy_r,
        "equal_weight": ew,
        "momentum_12_1": mom,
        "low_vol": lv,
        "naive_blend": naive_blend([spy_r, ew, mom, lv]),
    }
