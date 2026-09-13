"""Transaction cost model.

Convention
----------
Costs are applied per unit of **gross turnover** per period, defined as

    turnover_t = sum_i |w_{i,t} - w_{i,t-1}|

For a fully invested long-only portfolio (``sum_i w_i = 1``), a rebalance that
touches 30% of the book on each side yields turnover 0.6; going 100% cash →
100% invested yields 1.0; a full rotation (liquidate + reinvest) yields 2.0.

The three cost components — spread, commission, slippage — are quoted in **bps
per unit of gross turnover** and are summed. Defaults are calibrated for
mega-cap US equity execution:

    spread     5 bps    bid-ask crossing cost
    commission 1 bps    broker fee assumption
    slippage   2 bps    impact and timing risk
    total      8 bps    per unit gross turnover

These are illustrative. Sensitivity-test each component separately when
comparing strategies.

Execution timing convention (documented here, enforced downstream)
------------------------------------------------------------------
Signals are computed on close of day ``t`` and positions are entered at open
of day ``t+1``. Turnover on day ``t`` reflects the transition from
``w_{t-1}`` to ``w_t``, which physically executes at the open of day ``t``;
the return series to which costs are subtracted must correspond to that
same day.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_SPREAD_BPS = 5.0
DEFAULT_COMMISSION_BPS = 1.0
DEFAULT_SLIPPAGE_BPS = 2.0

_BPS_PER_UNIT = 10_000.0


def total_cost_bps(
    spread_bps: float = DEFAULT_SPREAD_BPS,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> float:
    for bps, name in [
        (spread_bps, "spread_bps"),
        (commission_bps, "commission_bps"),
        (slippage_bps, "slippage_bps"),
    ]:
        if bps < 0:
            raise ValueError(f"{name} must be non-negative, got {bps}")
    return spread_bps + commission_bps + slippage_bps


def turnover_from_weights(weights: pd.DataFrame) -> pd.Series:
    """Per-period gross turnover from a weight time series.

    NaN weights are treated as zero (a name absent from the portfolio has zero
    weight). The pre-history state before ``weights.index[0]`` is also treated
    as zero, so the first row's turnover reflects the initial capital
    deployment out of cash.
    """
    w = weights.fillna(0.0)
    prev = w.shift(1).fillna(0.0)
    turnover = (w - prev).abs().sum(axis=1)
    turnover.name = "turnover"
    return turnover


def cost_from_turnover(
    turnover: pd.Series,
    spread_bps: float = DEFAULT_SPREAD_BPS,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> pd.Series:
    """Per-period cost as a fraction: ``turnover_t * total_bps / 10_000``."""
    total = total_cost_bps(spread_bps, commission_bps, slippage_bps)
    cost = turnover * (total / _BPS_PER_UNIT)
    cost.name = "cost"
    return cost


def apply_costs(
    returns: pd.Series,
    turnover: pd.Series,
    spread_bps: float = DEFAULT_SPREAD_BPS,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> pd.Series:
    """Return ``returns - cost`` with the two series aligned on their index."""
    if not returns.index.equals(turnover.index):
        raise ValueError(
            "returns and turnover must share the same index; "
            "align (or reindex) upstream"
        )
    cost = cost_from_turnover(turnover, spread_bps, commission_bps, slippage_bps)
    return returns - cost
