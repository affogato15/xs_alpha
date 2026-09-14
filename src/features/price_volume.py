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
