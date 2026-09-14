"""Fractional differentiation (López de Prado, *Advances in Financial ML*, Ch. 5).

Standard practice — use `log_return` — makes the price series stationary but
kills all long-run memory. `log_price` retains memory but is non-stationary.
Fractional differentiation with `d ∈ (0, 1)` is the compromise: differentiate
just enough to pass ADF, no more.

Weights are the truncated binomial coefficients

    w_0 = 1
    w_k = -w_{k-1} · (d - k + 1) / k

with truncation at `|w_k| < threshold` to bound the effective window.

Per-ticker calibration: the smallest `d` at which the augmented Dickey-Fuller
test rejects unit root at the specified significance level. Cheap to
implement, potentially adds slow-trend signal that standard log-return based
features do not carry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

DEFAULT_THRESHOLD = 1e-4
DEFAULT_ALPHA = 0.05


def frac_diff_weights(
    d: float, threshold: float = DEFAULT_THRESHOLD, max_size: int = 10_000
) -> np.ndarray:
    """Truncated binomial coefficients w_k for fractional order `d`.

    Terminates when `|w_k|` falls below `threshold`. `w_0` is always 1.
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")
    weights = [1.0]
    for k in range(1, max_size):
        w_k = -weights[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        weights.append(w_k)
    return np.asarray(weights, dtype=float)


def frac_diff(
    series: pd.Series | np.ndarray,
    d: float,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.Series:
    """Fixed-width-window fractional differentiation of a single series.

    Values at positions with fewer than `len(weights)` prior observations
    (or with any NaN in the window) return NaN. The window size is
    determined by `d` and `threshold` — larger `d` and smaller `threshold`
    produce longer windows.
    """
    weights = frac_diff_weights(d, threshold)
    L = len(weights)
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    result = np.full(n, np.nan)
    weights_flip = weights[::-1]      # so np.dot with a window aligns w_0 with x_t
    for t in range(L - 1, n):
        window = arr[t - L + 1 : t + 1]
        if np.isnan(window).any():
            continue
        result[t] = float(np.dot(weights_flip, window))
    if isinstance(series, pd.Series):
        return pd.Series(result, index=series.index, name=series.name)
    return pd.Series(result)


def calibrate_min_d(
    series: pd.Series | np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    d_grid: np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_obs: int = 60,
) -> float:
    """Smallest `d ∈ (0, 1)` at which ADF rejects unit root at `alpha`.

    Iterates `d_grid` in increasing order, applies `frac_diff`, runs ADF on
    the resulting stationary candidate. Returns the first `d` that passes;
    if none does, returns the last grid point (the caller decides whether
    that is acceptable).
    """
    if d_grid is None:
        d_grid = np.arange(0.05, 0.96, 0.05)

    s = pd.Series(np.asarray(series, dtype=float)).dropna()
    for d in d_grid:
        fd = frac_diff(s, float(d), threshold=threshold).dropna()
        if len(fd) < min_obs:
            continue
        try:
            adf_stat, p_value, *_ = adfuller(fd.to_numpy(), autolag="AIC")
        except Exception:
            continue
        if p_value < alpha:
            return float(d)
    return float(d_grid[-1])


def frac_diff_log_price(
    prices: pd.DataFrame,
    d_per_ticker: dict[str, float],
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Wide-format frac-diff of log-price per ticker at its calibrated `d`.

    Tickers with no calibrated `d` (missing from `d_per_ticker`) produce
    NaN columns.
    """
    log_prices = np.log(prices)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    for ticker in prices.columns:
        d = d_per_ticker.get(ticker)
        if d is None:
            continue
        out[ticker] = frac_diff(log_prices[ticker], float(d), threshold=threshold)
    return out
