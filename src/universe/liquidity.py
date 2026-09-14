"""Liquidity filters for the investable universe.

Computes trailing average dollar volume and a boolean pass/fail mask per
(date, ticker). Applied as an additional filter layered *on top of* PIT
membership — a ticker must be both an index member and liquid at the
as-of date to be investable.

Defaults are calibrated for a broad US equity universe. S&P 500 members
inherently satisfy them; the filter matters more when we extend to S&P 900
or Russell 1000 (Phase 1.5+) where illiquid names appear.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_MIN_ADV_USD = 1e7      # $10M average daily dollar volume
DEFAULT_MIN_PRICE = 5.0        # no penny stocks
DEFAULT_LOOKBACK = 20          # trading days (~1 month)


def avg_dollar_volume(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """Trailing `lookback`-day mean of ``close * volume`` per ticker.

    Both inputs are wide DataFrames indexed by date with tickers on columns.
    NaN in either input produces NaN in the corresponding output cell.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    _require_aligned(prices, volume)
    return (prices * volume).rolling(lookback, min_periods=lookback).mean()


def liquidity_mask(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_price: float = DEFAULT_MIN_PRICE,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """Boolean mask (date × ticker) of tickers passing the liquidity filter.

    A cell is True iff both (a) trailing `lookback`-day average dollar volume
    exceeds `min_adv_usd`, and (b) the closing price on that date is at
    least `min_price`. Rows in the warmup period (before `lookback` data
    points exist for a ticker) are False.
    """
    _require_aligned(prices, volume)
    adv = avg_dollar_volume(prices, volume, lookback)
    adv_ok = adv >= min_adv_usd
    price_ok = prices >= min_price
    return (adv_ok & price_ok).fillna(False)


def liquid_tickers_at(
    mask: pd.DataFrame,
    as_of,
) -> list[str]:
    """Return the sorted list of tickers whose mask row at `as_of` is True.

    If `as_of` is not in the mask's index, uses the latest date at or before
    `as_of` (forward-fill semantics — you use the most recent known state
    of the filter, not a future one).
    """
    ts = pd.Timestamp(as_of)
    valid_dates = mask.index[mask.index <= ts]
    if len(valid_dates) == 0:
        return []
    row = mask.loc[valid_dates[-1]]
    return sorted(row[row].index.tolist())


def _require_aligned(prices: pd.DataFrame, volume: pd.DataFrame) -> None:
    if not prices.index.equals(volume.index):
        raise ValueError("prices and volume must share the same date index")
    if not prices.columns.equals(volume.columns):
        raise ValueError("prices and volume must share the same ticker columns")
