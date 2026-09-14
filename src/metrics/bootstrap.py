"""Block-bootstrap confidence intervals for Sharpe and rank IC.

Standard bootstrap assumes independent observations. Financial time series
have positive serial correlation, so plain resampling underestimates
uncertainty. Moving-block bootstrap (Kunsch 1989) mitigates this by
resampling contiguous blocks of length `block_len`, preserving short-run
autocorrelation structure while still generating variance across draws.

Typical `block_len` for daily equity returns: 5-20 (roughly a week to a
month). The exact choice is not critical for coverage but affects
efficiency; we default to 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class BootstrapResult:
    mean: float
    ci_low: float          # 2.5th percentile
    ci_high: float         # 97.5th percentile
    se: float              # bootstrap standard error
    values: np.ndarray     # full distribution (n_iters values)


def block_bootstrap_scalar(
    series: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_iters: int = 10_000,
    block_len: int = 5,
    seed: int = 0,
) -> BootstrapResult:
    """Moving-block bootstrap distribution of `statistic(series)`.

    Blocks of length `block_len` are sampled with replacement starting from
    any position where a full block fits, then concatenated and truncated to
    the original length. `statistic` is applied to each resample.
    """
    arr = np.asarray(series, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"series must be 1-D, got shape {arr.shape}")
    n = len(arr)
    if n < 2:
        raise ValueError(f"series too short for bootstrap: n={n}")
    if block_len < 1 or block_len > n:
        raise ValueError(f"block_len must be in [1, {n}], got {block_len}")

    n_blocks = int(np.ceil(n / block_len))
    max_start = n - block_len + 1
    rng = np.random.default_rng(seed)

    values = np.empty(n_iters, dtype=float)
    for i in range(n_iters):
        starts = rng.integers(0, max_start, size=n_blocks)
        parts = [arr[s : s + block_len] for s in starts]
        resample = np.concatenate(parts)[:n]
        values[i] = statistic(resample)

    return BootstrapResult(
        mean=float(np.mean(values)),
        ci_low=float(np.percentile(values, 2.5)),
        ci_high=float(np.percentile(values, 97.5)),
        se=float(np.std(values, ddof=1)),
        values=values,
    )


def block_bootstrap_sharpe(
    returns: pd.Series | np.ndarray,
    n_iters: int = 10_000,
    block_len: int = 5,
    rf: float = 0.0,
    periods_per_year: int = 252,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap distribution of the annualised Sharpe ratio."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]

    def _stat(x: np.ndarray) -> float:
        excess = x - rf / periods_per_year
        std = excess.std(ddof=1)
        if std == 0:
            return 0.0
        return float(excess.mean() / std * np.sqrt(periods_per_year))

    return block_bootstrap_scalar(r, _stat, n_iters, block_len, seed)


def block_bootstrap_ic(
    preds: pd.Series,
    targets: pd.Series,
    n_iters: int = 10_000,
    block_len: int = 5,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap distribution of mean cross-sectional rank IC.

    Both inputs must share a `(date, ticker)` MultiIndex. The date-level IC
    series is computed once, then block-bootstrapped over dates so that the
    per-date cross-sectional structure is preserved.
    """
    df = pd.concat({"pred": preds, "target": targets}, axis=1).dropna()
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError("preds and targets must share a (date, ticker) MultiIndex")

    ic_by_date: list[float] = []
    for _, chunk in df.groupby(level=0):
        if len(chunk) < 2:
            continue
        rho, _ = spearmanr(chunk["pred"].to_numpy(), chunk["target"].to_numpy())
        if np.isfinite(rho):
            ic_by_date.append(float(rho))
    if not ic_by_date:
        raise ValueError("no dates with >= 2 non-NaN observations")

    return block_bootstrap_scalar(
        np.asarray(ic_by_date), np.mean, n_iters, block_len, seed
    )
