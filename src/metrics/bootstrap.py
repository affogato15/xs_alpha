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


def _sample_block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Sample block-bootstrap positional indices of total length n."""
    n_blocks = int(np.ceil(n / block_len))
    max_start = n - block_len + 1
    starts = rng.integers(0, max_start, size=n_blocks)
    parts = [np.arange(s, s + block_len) for s in starts]
    return np.concatenate(parts)[:n]


def _summarise(values: np.ndarray) -> BootstrapResult:
    return BootstrapResult(
        mean=float(np.mean(values)),
        ci_low=float(np.percentile(values, 2.5)),
        ci_high=float(np.percentile(values, 97.5)),
        se=float(np.std(values, ddof=1)),
        values=values,
    )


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

    rng = np.random.default_rng(seed)
    values = np.empty(n_iters, dtype=float)
    for i in range(n_iters):
        idx = _sample_block_indices(n, block_len, rng)
        values[i] = statistic(arr[idx])

    return _summarise(values)


def block_bootstrap_delta_scalar(
    series_a: np.ndarray,
    series_b: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_iters: int = 10_000,
    block_len: int = 5,
    seed: int = 0,
) -> BootstrapResult:
    """Paired block-bootstrap of `statistic(a) - statistic(b)`.

    Both series are resampled with the **same** block indices in each
    iteration. This pairing reduces the variance of the delta relative to
    two independent bootstraps and gives the correct CI when the two series
    are correlated (which they will be for two models trained on the same
    dates).
    """
    a = np.asarray(series_a, dtype=float)
    b = np.asarray(series_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"series_a shape {a.shape} != series_b shape {b.shape}")
    n = len(a)
    if n < 2:
        raise ValueError(f"series too short for bootstrap: n={n}")
    if block_len < 1 or block_len > n:
        raise ValueError(f"block_len must be in [1, {n}], got {block_len}")

    rng = np.random.default_rng(seed)
    values = np.empty(n_iters, dtype=float)
    for i in range(n_iters):
        idx = _sample_block_indices(n, block_len, rng)
        values[i] = statistic(a[idx]) - statistic(b[idx])

    return _summarise(values)


def _sharpe_stat_factory(rf: float, periods_per_year: int) -> Callable[[np.ndarray], float]:
    def _stat(x: np.ndarray) -> float:
        excess = x - rf / periods_per_year
        std = excess.std(ddof=1)
        if std == 0:
            return 0.0
        return float(excess.mean() / std * np.sqrt(periods_per_year))
    return _stat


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
    return block_bootstrap_scalar(
        r, _sharpe_stat_factory(rf, periods_per_year), n_iters, block_len, seed
    )


def block_bootstrap_delta_sharpe(
    returns_a: pd.Series | np.ndarray,
    returns_b: pd.Series | np.ndarray,
    n_iters: int = 10_000,
    block_len: int = 5,
    rf: float = 0.0,
    periods_per_year: int = 252,
    seed: int = 0,
) -> BootstrapResult:
    """Paired bootstrap of `Sharpe(a) − Sharpe(b)`.

    Series are aligned on their pandas index (if provided) or by position
    (if arrays). NaN on either side drops that observation from both.
    """
    if isinstance(returns_a, pd.Series) and isinstance(returns_b, pd.Series):
        joined = pd.concat({"a": returns_a, "b": returns_b}, axis=1).dropna()
        a, b = joined["a"].to_numpy(), joined["b"].to_numpy()
    else:
        a = np.asarray(returns_a, dtype=float)
        b = np.asarray(returns_b, dtype=float)
        mask = ~(np.isnan(a) | np.isnan(b))
        a, b = a[mask], b[mask]
    return block_bootstrap_delta_scalar(
        a, b, _sharpe_stat_factory(rf, periods_per_year), n_iters, block_len, seed
    )


def _per_date_ic(preds: pd.Series, targets: pd.Series) -> dict:
    """Cross-sectional Spearman IC per date. Returns {timestamp: rho}."""
    df = pd.concat({"pred": preds, "target": targets}, axis=1).dropna()
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError("preds and targets must share a (date, ticker) MultiIndex")
    out: dict = {}
    for d, chunk in df.groupby(level=0):
        if len(chunk) < 2:
            continue
        rho, _ = spearmanr(chunk["pred"].to_numpy(), chunk["target"].to_numpy())
        if np.isfinite(rho):
            out[d] = float(rho)
    return out


def block_bootstrap_ic(
    preds: pd.Series,
    targets: pd.Series,
    n_iters: int = 10_000,
    block_len: int = 5,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap distribution of mean cross-sectional rank IC."""
    ic_map = _per_date_ic(preds, targets)
    if not ic_map:
        raise ValueError("no dates with >= 2 non-NaN observations")
    return block_bootstrap_scalar(
        np.asarray(list(ic_map.values())), np.mean, n_iters, block_len, seed
    )


def block_bootstrap_delta_ic(
    preds_a: pd.Series,
    preds_b: pd.Series,
    targets: pd.Series,
    n_iters: int = 10_000,
    block_len: int = 5,
    seed: int = 0,
) -> BootstrapResult:
    """Paired bootstrap of `IC(a) − IC(b)`.

    Per-date ICs are computed independently for a and b, then aligned on
    the common dates and bootstrapped with **shared** block indices —
    reduces variance when both models trade on the same regime signal.
    """
    ic_a = _per_date_ic(preds_a, targets)
    ic_b = _per_date_ic(preds_b, targets)
    common = sorted(set(ic_a) & set(ic_b))
    if len(common) < 2:
        raise ValueError(f"only {len(common)} common dates between the two models")
    a = np.asarray([ic_a[d] for d in common])
    b = np.asarray([ic_b[d] for d in common])
    return block_bootstrap_delta_scalar(a, b, np.mean, n_iters, block_len, seed)
