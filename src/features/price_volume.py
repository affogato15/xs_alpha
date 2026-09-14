"""Price- and volume-derived features for the cross-sectional model.

Each function takes wide `(date × ticker)` DataFrames (prices in adjusted
close, volume in shares) and returns a wide DataFrame of the same shape
with the feature value per (date, ticker). Leading rows in the lookback
warmup are NaN — callers drop incomplete rows before training.

Every feature is deliberately causal: at time `t` it uses only data with
timestamp `<= t`. This is verified by `assert_feature_lookback` in tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_return(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """log(P_t / P_{t-horizon}) per ticker.

    A positive value means the price rose over the last `horizon` days.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    return np.log(prices / prices.shift(horizon))


def realized_vol(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Annualised standard deviation of daily log returns over `lookback` days."""
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")
    daily_log_r = np.log(prices / prices.shift(1))
    return daily_log_r.rolling(lookback).std() * np.sqrt(252)


def bollinger_position(prices: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """(price - rolling_mean) / rolling_std over `lookback` days.

    Dimensionless z-score of the current price against its own recent
    trajectory. Typical range roughly ±3.
    """
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")
    m = prices.rolling(lookback).mean()
    s = prices.rolling(lookback).std()
    return (prices - m) / s


def rsi_like(prices: pd.DataFrame, lookback: int = 14) -> pd.DataFrame:
    """Fraction of the past `lookback` days on which the price rose.

    A simpler causal analogue of the classic RSI without exponential
    smoothing. Range [0, 1]; 0.5 is neutral.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    daily_change = prices.diff()
    up = (daily_change > 0).astype(float)
    return up.rolling(lookback).mean()


def volume_ratio(
    volume: pd.DataFrame, short: int = 5, long: int = 60
) -> pd.DataFrame:
    """Short-window mean volume divided by long-window mean volume.

    Values above 1 indicate elevated recent volume vs the long-run baseline.
    """
    if short < 1 or long < 1:
        raise ValueError(f"short and long must be >= 1, got {short}, {long}")
    if short >= long:
        raise ValueError(f"short ({short}) must be < long ({long})")
    return volume.rolling(short).mean() / volume.rolling(long).mean()


def distance_from_52w_high(
    prices: pd.DataFrame, lookback: int = 252
) -> pd.DataFrame:
    """(price_t / max(price_{t-lookback..t}) - 1.

    Non-positive; 0 = at the rolling-window high (typically 1-year). The
    52-week-high effect (George & Hwang, 2004) documents that names near
    their peak tend to outperform.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    rolling_max = prices.rolling(lookback).max()
    return prices / rolling_max - 1.0


def return_skew(prices: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """Rolling skewness of daily log returns.

    Fisher-Pearson coefficient. Symmetric distribution → 0; right-tailed → >0;
    left-tailed → <0. Bali-Cakici-Whitelaw (2011) MAX effect and related
    literature find that idiosyncratic skew has cross-sectional predictive
    power.
    """
    if lookback < 4:
        raise ValueError(f"lookback must be >= 4 for skew, got {lookback}")
    daily_log_r = np.log(prices / prices.shift(1))
    return daily_log_r.rolling(lookback).skew()


def return_kurt(prices: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """Rolling **excess** kurtosis of daily log returns.

    pandas.rolling.kurt() returns excess kurtosis (Gaussian → 0). Values >0
    indicate fat tails. Complements realized_vol by capturing distribution
    shape beyond the second moment.
    """
    if lookback < 4:
        raise ValueError(f"lookback must be >= 4 for kurt, got {lookback}")
    daily_log_r = np.log(prices / prices.shift(1))
    return daily_log_r.rolling(lookback).kurt()


def amihud_illiquidity(
    prices: pd.DataFrame, volume: pd.DataFrame, lookback: int = 20
) -> pd.DataFrame:
    """|daily return| / dollar volume, averaged over `lookback` days.

    Amihud (2002) illiquidity measure — a proxy for price impact per dollar
    traded. Higher values indicate less liquid names where the same trade
    moves the price more. Independent from `volume_ratio` (which tracks
    volume trend, not price sensitivity to it). Zero-volume days are treated
    as NaN.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    daily_ret_abs = (prices / prices.shift(1) - 1.0).abs()
    dollar_vol = (prices * volume).replace(0, np.nan)
    illiq = daily_ret_abs / dollar_vol
    return illiq.rolling(lookback).mean()


def momentum_12_1(
    prices: pd.DataFrame,
    long_lookback: int = 252,
    short_lookback: int = 21,
) -> pd.DataFrame:
    """12-1 month momentum: `log(P_{t-short_lookback} / P_{t-long_lookback})`.

    The canonical Jegadeesh-Titman (1993) momentum signal: return over the
    past 12 months excluding the most recent 1 month, to sidestep short-
    term reversal (Jegadeesh 1990) contamination.

    Phase 3.1 decile analysis found this signal has NEGATIVE aggregate rank
    IC on our 2015-2024 S&P 500 window (D10 − D1 = −0.53% per 20-day
    period). The feature is included anyway; downstream models can learn
    the sign.
    """
    if long_lookback <= short_lookback:
        raise ValueError(
            f"long_lookback ({long_lookback}) must exceed short_lookback ({short_lookback})"
        )
    if short_lookback < 1:
        raise ValueError(f"short_lookback must be >= 1, got {short_lookback}")
    return np.log(prices.shift(short_lookback) / prices.shift(long_lookback))


def rolling_beta(
    prices: pd.DataFrame,
    market_prices: pd.Series,
    lookback: int = 60,
) -> pd.DataFrame:
    """Rolling regression coefficient of daily log returns on the market.

    For each ticker `i` at each date `t`:
        β_{i,t} = cov(r_i, r_M | last `lookback` days) / var(r_M | last `lookback`)

    `market_prices` is a single-ticker close series (usually SPY). Uses
    `pandas.rolling.cov(other=Series)` and `rolling.var()` — both default to
    ddof=1 for consistent unbiased estimators.
    """
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")
    daily_r = np.log(prices / prices.shift(1))
    market_r = np.log(market_prices / market_prices.shift(1)).reindex(daily_r.index)
    cov = daily_r.rolling(lookback).cov(market_r)
    var_m = market_r.rolling(lookback).var()
    return cov.div(var_m, axis=0)


def idio_vol(
    prices: pd.DataFrame,
    market_prices: pd.Series,
    lookback: int = 60,
) -> pd.DataFrame:
    """Annualised idiosyncratic volatility — std of residuals from a
    rolling market-model regression, computed via variance decomposition.

    Given rolling `β_{i,t}` from `rolling_beta`:
        Var(r_i) = β_{i,t}² · Var(r_M) + Var(ε_i)
        idio_vol_{i,t} = sqrt(Var(ε_i)) × sqrt(252)

    Provides a signal orthogonal to `realized_vol` (which is total vol,
    not idio-specific).
    """
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")
    daily_r = np.log(prices / prices.shift(1))
    market_r = np.log(market_prices / market_prices.shift(1))
    market_r = market_r.reindex(daily_r.index)

    beta = rolling_beta(prices, market_prices, lookback)
    var_r = daily_r.rolling(lookback).var()
    var_m = market_r.rolling(lookback).var()

    var_idio = (var_r - beta.pow(2).mul(var_m, axis=0)).clip(lower=0)
    return var_idio.pow(0.5) * np.sqrt(252)
