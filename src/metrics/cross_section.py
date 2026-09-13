"""Cross-sectional metrics.

Inputs are `pd.Series` indexed by a two-level MultiIndex `(date, ticker)`.
Cross-sectional Spearman IC per date, then aggregated across dates — this is
the primary metric for a ranking model, replacing classification accuracy in
the ml_alpha_model predecessor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class RankICResult:
    mean: float
    t_stat: float
    n_dates: int


def _align(preds: pd.Series, targets: pd.Series) -> pd.DataFrame:
    df = pd.concat({"pred": preds, "target": targets}, axis=1).dropna()
    if df.empty:
        raise ValueError("no overlapping non-NaN observations")
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError("preds and targets must share a (date, ticker) MultiIndex")
    return df


def rank_ic(preds: pd.Series, targets: pd.Series) -> RankICResult:
    """Cross-sectional Spearman IC, averaged across dates.

    Returns mean IC, its t-stat (`mean / (std / sqrt(n))`) and the number of
    dates that had at least 2 non-NaN cross-sectional observations.
    """
    df = _align(preds, targets)
    ics: list[float] = []
    for _, chunk in df.groupby(level=0):
        if len(chunk) < 2:
            continue
        rho, _ = spearmanr(chunk["pred"].to_numpy(), chunk["target"].to_numpy())
        if np.isfinite(rho):
            ics.append(float(rho))
    if not ics:
        raise ValueError("no dates with >= 2 non-NaN observations")

    arr = np.asarray(ics)
    mean = float(arr.mean())
    n = len(arr)
    if n < 2:
        t_stat = float("inf") if mean != 0 else 0.0
    else:
        std = float(arr.std(ddof=1))
        t_stat = (
            mean / (std / np.sqrt(n)) if std > 0
            else (float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0)
        )
    return RankICResult(mean=mean, t_stat=t_stat, n_dates=n)


def top_decile_minus_universe(
    preds: pd.Series, targets: pd.Series, quantile: float = 0.9
) -> float:
    """Mean-across-dates return of top-`quantile` prediction bucket minus
    universe mean.

    Dates with fewer than 10 non-NaN observations are skipped (a top decile is
    ill-defined with too few names).
    """
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    df = _align(preds, targets)
    diffs: list[float] = []
    for _, chunk in df.groupby(level=0):
        if len(chunk) < 10:
            continue
        threshold = chunk["pred"].quantile(quantile)
        top = chunk[chunk["pred"] >= threshold]
        if top.empty:
            continue
        diffs.append(float(top["target"].mean() - chunk["target"].mean()))
    if not diffs:
        raise ValueError("no dates with >= 10 non-NaN observations")
    return float(np.mean(diffs))
