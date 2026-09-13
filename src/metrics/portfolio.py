"""Portfolio-level performance metrics.

All functions accept a `pd.Series` (or array-like) of per-period simple returns
(`r_t = P_t / P_{t-1} - 1`). The equity curve is computed with `eq_0 = 1`.

Annualisation uses `periods_per_year` (default 252 = trading days).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

_EULER_GAMMA = 0.5772156649015329


def _to_array(returns: pd.Series | np.ndarray | list) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {r.shape}")
    return r


def _equity_curve(returns: np.ndarray) -> np.ndarray:
    return np.concatenate([[1.0], np.cumprod(1.0 + returns)])


def sharpe(
    returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252
) -> float:
    r = _to_array(returns)
    if len(r) < 2:
        raise ValueError("need at least 2 returns for Sharpe")
    excess = r - rf / periods_per_year
    std = excess.std(ddof=1)
    mean = excess.mean()
    if std == 0:
        return float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
    return float(mean / std * np.sqrt(periods_per_year))


def sortino(
    returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252
) -> float:
    r = _to_array(returns)
    if len(r) < 2:
        raise ValueError("need at least 2 returns for Sortino")
    excess = r - rf / periods_per_year
    downside = np.minimum(excess, 0.0)
    dstd = np.sqrt(np.mean(downside ** 2))
    mean = excess.mean()
    if dstd == 0:
        return float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
    return float(mean / dstd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Max peak-to-trough decline of the equity curve, as a positive fraction."""
    r = _to_array(returns)
    if len(r) == 0:
        return 0.0
    eq = _equity_curve(r)
    running_max = np.maximum.accumulate(eq)
    dd = (running_max - eq) / running_max
    return float(dd.max())


def calmar(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised return divided by max drawdown."""
    r = _to_array(returns)
    if len(r) < 1:
        raise ValueError("need at least 1 return")
    eq = _equity_curve(r)
    ann_return = eq[-1] ** (periods_per_year / len(r)) - 1
    dd = max_drawdown(returns)
    if dd == 0:
        return float("inf") if ann_return > 0 else 0.0
    return float(ann_return / dd)


def time_to_recovery(returns: pd.Series) -> int | None:
    """Periods from the trough of the max drawdown until the equity curve
    reclaims the prior peak. `None` if the curve never recovers.
    """
    r = _to_array(returns)
    if len(r) == 0:
        return 0
    eq = _equity_curve(r)
    running_max = np.maximum.accumulate(eq)
    dd = (running_max - eq) / running_max
    if dd.max() == 0:
        return 0
    trough_idx = int(np.argmax(dd))
    prev_peak = running_max[trough_idx]
    post = eq[trough_idx:]
    recovered = np.where(post >= prev_peak)[0]
    if len(recovered) == 0:
        return None
    return int(recovered[0])


def deflated_sharpe(
    sharpe: float,
    n_trials: int,
    skew: float,
    kurt: float,
    n_obs: int,
    sr_variance: float = 1.0,
) -> float:
    """Deflated Sharpe Ratio (López de Prado 2014).

    Args
    ----
    sharpe : non-annualised per-period Sharpe of the winning configuration.
    n_trials : number of hyperparameter / configuration trials that produced
        this winner (must be >= 2 for deflation to be defined).
    skew : sample skewness of the return series.
    kurt : sample kurtosis (**not** excess — Gaussian is 3).
    n_obs : number of return observations.
    sr_variance : variance of Sharpe estimates across the trials. When the
        individual trial Sharpes are not retained, `1.0` is the customary
        stand-in (assumes unit variance across configurations).

    Returns
    -------
    Probability that the observed Sharpe survives the multiple-testing null.
    Values near 1 indicate a Sharpe that is unlikely to have arisen from
    inspection alone; values near 0.5 or below indicate the winning Sharpe is
    plausibly just the best of many.
    """
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2 for deflation to be meaningful")
    if n_obs < 2:
        raise ValueError("n_obs must be >= 2")
    if sr_variance <= 0:
        raise ValueError("sr_variance must be positive")

    z1 = norm.ppf(1 - 1 / n_trials)
    z2 = norm.ppf(1 - 1 / (n_trials * np.e))
    expected_max_sr = np.sqrt(sr_variance) * (
        (1 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
    )

    denom_sq = 1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2
    if denom_sq <= 0:
        raise ValueError(
            f"DSR denominator is non-positive ({denom_sq}); check skew/kurt/sharpe"
        )

    z = (sharpe - expected_max_sr) * np.sqrt(n_obs - 1) / np.sqrt(denom_sq)
    return float(norm.cdf(z))
