"""Position-sizing primitives.

All five weight-assignment schemes take a rebalance-date-indexed score
matrix (and optional volatility matrix) and return weights of the same
shape. The caller is responsible for reindexing to daily frequency and
`shift(1)` — that separation is enforced in `run_portfolio_backtest`
(4.D) so signals are never used on the day they were formed.

PIT-membership filtering happens inside these functions (via
`get_universe(as_of=row.name.date())`) so a name that was not a
universe member on the rebalance date is excluded regardless of whether
its score is finite.

The five schemes represent a spectrum of trust in the underlying score:

- `equal_weight_top_frac`     — trust only rank, ignore magnitude
- `rank_weighted_top_frac`    — trust rank ordinal (1..k), ignore raw score
- `inverse_vol_top_frac`      — trust rank; weight ∝ 1/σ within top-k
- `prediction_weighted_top_frac` — trust magnitude (Phase 4.0 showed this
                                   underperforms EW for our A3 signal)
- `pred_x_invvol_top_frac`    — trust both

Phase 4.0 (`docs/phase4_attribution.md`) documented that
prediction-weighted underperforms equal-weight on the A3 LightGBM
signal because boosted-tree magnitudes are poorly calibrated. Rank- or
volatility-based weighting is expected to be more robust.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.universe.pit import get_universe


def _pit_valid(row: pd.Series) -> pd.Series:
    """Return the subset of `row` (a per-date score series) that is
    both non-NaN and a PIT member on `row.name`."""
    pit = set(get_universe(row.name.date()))
    dropped = row.dropna()
    return dropped[dropped.index.isin(pit)]


def _select_top_frac(row: pd.Series, top_frac: float) -> pd.Series:
    """Return the top-`top_frac` of the row's PIT-valid values."""
    valid = _pit_valid(row)
    if len(valid) == 0:
        return valid  # empty
    k = max(1, int(len(valid) * top_frac))
    return valid.nlargest(k)


def _empty_row(row: pd.Series) -> pd.Series:
    return pd.Series(0.0, index=row.index)


# ---------- Sizing schemes ----------------------------------------------


def equal_weight_top_frac(scores: pd.DataFrame, top_frac: float = 0.1) -> pd.DataFrame:
    """Top-`top_frac` PIT-valid names equal-weighted."""
    def _row(row: pd.Series) -> pd.Series:
        top = _select_top_frac(row, top_frac)
        if top.empty:
            return _empty_row(row)
        w = _empty_row(row)
        w.loc[top.index] = 1.0 / len(top)
        return w
    return scores.apply(_row, axis=1)


def rank_weighted_top_frac(scores: pd.DataFrame, top_frac: float = 0.1) -> pd.DataFrame:
    """Top-`top_frac` weighted linearly by ordinal rank (1 to k).

    The highest-scored name gets the highest weight; the k-th highest
    gets the lowest — but weight is proportional to rank position, not
    raw score. Insulates against boosted-tree magnitude noise while
    still favouring higher-confidence picks.
    """
    def _row(row: pd.Series) -> pd.Series:
        top = _select_top_frac(row, top_frac)
        if top.empty:
            return _empty_row(row)
        k = len(top)
        ranks = pd.Series(np.arange(1, k + 1), index=top.sort_values().index)
        weights = ranks / ranks.sum()
        w = _empty_row(row)
        w.loc[weights.index] = weights
        return w
    return scores.apply(_row, axis=1)


def prediction_weighted_top_frac(scores: pd.DataFrame, top_frac: float = 0.1) -> pd.DataFrame:
    """Top-`top_frac` weighted by `score - min_top_score` (long-only).

    Documented in Phase 4.0 to underperform equal-weight on our A3
    signal. Retained for ablation comparability.
    """
    def _row(row: pd.Series) -> pd.Series:
        top = _select_top_frac(row, top_frac)
        if top.empty:
            return _empty_row(row)
        shifted = top - top.min()
        total = shifted.sum()
        if total <= 0:
            weights = pd.Series(1.0 / len(top), index=top.index)
        else:
            weights = shifted / total
        w = _empty_row(row)
        w.loc[weights.index] = weights
        return w
    return scores.apply(_row, axis=1)


def inverse_vol_top_frac(
    scores: pd.DataFrame, vols: pd.DataFrame, top_frac: float = 0.1
) -> pd.DataFrame:
    """Top-`top_frac` weighted inversely proportional to trailing vol.

    Assumes `vols` is aligned to `scores` (same index and columns) and
    contains a per-ticker realized-vol proxy (e.g. `realized_vol_60`
    from Phase 2.A). Names with zero or NaN vol are dropped.
    """
    def _row(row: pd.Series) -> pd.Series:
        top = _select_top_frac(row, top_frac)
        if top.empty:
            return _empty_row(row)
        row_vols = vols.loc[row.name, top.index]
        inv_vol = 1.0 / row_vols.replace(0, np.nan)
        inv_vol = inv_vol.dropna()
        if len(inv_vol) == 0:
            return _empty_row(row)
        weights = inv_vol / inv_vol.sum()
        w = _empty_row(row)
        w.loc[weights.index] = weights
        return w
    return scores.apply(_row, axis=1)


def pred_x_invvol_top_frac(
    scores: pd.DataFrame, vols: pd.DataFrame, top_frac: float = 0.1
) -> pd.DataFrame:
    """Top-`top_frac` weighted by `(score - min) × (1/σ)` — combines
    prediction magnitude with vol-inverse penalty."""
    def _row(row: pd.Series) -> pd.Series:
        top = _select_top_frac(row, top_frac)
        if top.empty:
            return _empty_row(row)
        shifted = top - top.min()
        row_vols = vols.loc[row.name, top.index]
        inv_vol = 1.0 / row_vols.replace(0, np.nan)
        combined = shifted * inv_vol
        combined = combined.dropna()
        if len(combined) == 0 or combined.sum() <= 0:
            return _empty_row(row)
        weights = combined / combined.sum()
        w = _empty_row(row)
        w.loc[weights.index] = weights
        return w
    return scores.apply(_row, axis=1)
