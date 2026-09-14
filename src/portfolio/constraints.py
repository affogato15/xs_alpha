"""Portfolio constraint primitives.

Four pure functions that take a per-date weight vector (or turnover
transition) and adjust it to satisfy a constraint. All operate on a
single date's `pd.Series` of weights; DataFrame-level application is
`weights.apply(fn, axis=1)` or per-row iteration in a backtest loop.

- `cap_single_name(w, max_weight)`      : clip and iteratively renormalise
- `cap_by_sector(w, sector_map, cap)`   : per-sector total ≤ cap, renormalise
- `limit_turnover(prev, target, cap)`   : partial rebalance if move too big
- `beta_neutralize(w, betas, target, tol)` : shrink toward cash if β off

Idempotency: applying any of these to an already-satisfying weight
vector is a no-op (modulo numerical noise). Each function has a unit
test that asserts this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cap_single_name(
    weights: pd.Series, max_weight: float = 0.05, tol: float = 1e-9, max_iters: int = 100
) -> pd.Series:
    """Cap every weight at `max_weight`, redistribute the excess to uncapped
    names proportionally to their current weight. Preserves the total.
    """
    if max_weight <= 0 or max_weight > 1:
        raise ValueError(f"max_weight must be in (0, 1], got {max_weight}")

    total = weights.sum()
    if total <= 0:
        return weights.copy()

    w = weights.copy().astype(float)
    for _ in range(max_iters):
        over = w > max_weight + tol
        if not over.any():
            break
        # Clip the offenders
        clipped = w.clip(upper=max_weight)
        deficit = total - clipped.sum()
        # Uncapped names take the deficit proportionally
        uncapped = ~over & (clipped > 0)
        base = clipped[uncapped].sum()
        if base > 0 and deficit > 0:
            clipped[uncapped] += deficit * clipped[uncapped] / base
        w = clipped
    return w


def cap_by_sector(
    weights: pd.Series,
    sector_map: dict[str, str],
    max_sector_frac: float = 0.25,
) -> pd.Series:
    """Scale each over-cap sector down to the cap. Preserves the RATIO
    within each sector but NOT the global total — if any sector was over
    cap, `sum(out) < sum(in)`. The unallocated portion is implicit cash.

    When the cap and the number of sectors are jointly infeasible for
    fully-invested (e.g. 2 sectors both capped at 40% cannot sum to 1),
    this function returns the largest feasible allocation and leaves the
    rest as cash. Caller may then choose to renormalize globally
    (respecting some caps drift over) or accept the cash residual.
    """
    if max_sector_frac <= 0 or max_sector_frac > 1:
        raise ValueError(f"max_sector_frac must be in (0, 1], got {max_sector_frac}")

    w = weights.copy().astype(float)
    if w.sum() <= 0:
        return w

    sectors = pd.Series(
        [sector_map.get(t, "__UNKNOWN__") for t in w.index], index=w.index
    )
    totals = w.groupby(sectors).sum()
    for s in totals[totals > max_sector_frac].index:
        mask = sectors == s
        scale = max_sector_frac / totals[s]
        w[mask] *= scale
    return w


def limit_turnover(
    prev_weights: pd.Series,
    target_weights: pd.Series,
    max_turnover: float = 0.30,
) -> pd.Series:
    """If gross turnover `sum(|target - prev|)` exceeds `max_turnover`,
    move fractionally toward the target. Preserves `sum(w) = sum(prev)`
    when `sum(target) = sum(prev)` (typically both 1).
    """
    if max_turnover < 0:
        raise ValueError(f"max_turnover must be >= 0, got {max_turnover}")

    prev_al, tgt_al = prev_weights.align(target_weights, fill_value=0.0)
    diff = tgt_al - prev_al
    proposed = diff.abs().sum()
    if proposed <= max_turnover:
        return tgt_al.copy()
    fraction = max_turnover / proposed
    return prev_al + fraction * diff


def beta_neutralize(
    weights: pd.Series,
    betas: pd.Series,
    target_beta: float = 1.0,
    tolerance: float = 0.2,
) -> pd.Series:
    """Scale global exposure to bring portfolio β within `tolerance` of
    target. If current β within tolerance → no-op.

    Scale factor s = target / current_β. If s < 1, portfolio holds less
    than fully invested (rest = cash). If s > 1, we would need leverage
    to hit the target; in a long-only-no-leverage setting we cap at
    `1 / sum(weights)` so the portfolio stays at most fully invested
    (and does not hit the target).
    """
    if len(weights) == 0 or weights.sum() <= 0:
        return weights.copy()
    w_al, beta_al = weights.align(betas, fill_value=np.nan)
    w_al = w_al.fillna(0.0)
    beta_al = beta_al.fillna(0.0)
    denom = w_al.sum()
    if denom == 0:
        return weights.copy()

    portfolio_beta = float((w_al * beta_al).sum() / denom)
    if abs(portfolio_beta - target_beta) <= tolerance:
        return weights.copy()

    if portfolio_beta <= 0:
        return weights.copy()

    scale = target_beta / portfolio_beta
    # Cap so we never exceed fully invested
    max_scale = 1.0 / denom
    scale = min(scale, max_scale) if scale > 0 else scale
    return (w_al * scale).reindex_like(weights).fillna(0.0)
