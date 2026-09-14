"""Single entrypoint for portfolio backtesting.

Consolidates the reindex-forward-fill / shift(1) / cost-application
pipeline that was previously duplicated across four scripts
(`smoke_phase1.py`, `smoke_phase2.py`, `factor_attribution_phase2.py`,
`ablation_phase3.py`) — each with slightly different variants of
`_monthly_top_decile_weights_pit` and its associated backtest logic.

Every Phase 4 experiment (4.E ablation, 4.F long-short) uses this
primitive so numerical results are directly comparable across
sizing methods, rebalance frequencies, and constraints.

Convention
----------
`rebalance_weights` is a DataFrame indexed by *rebalance dates* only
(monthly, weekly, or per-date). Column labels are tickers. The function
reindexes to `prices.index` with forward-fill and shifts by one row
(`shift(1)`) so weights formed at rebalance date `t` are only in effect
from `t+1` onward. This enforces the T+1 execution convention documented
in `src/costs/model.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.costs import (
    DEFAULT_COMMISSION_BPS,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_SPREAD_BPS,
    apply_costs,
    turnover_from_weights,
)


@dataclass(frozen=True)
class CostConfig:
    spread_bps: float = DEFAULT_SPREAD_BPS
    commission_bps: float = DEFAULT_COMMISSION_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS


@dataclass(frozen=True)
class BacktestResult:
    gross_returns: pd.Series
    net_returns: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame     # daily (post-reindex-and-shift) weights


def run_portfolio_backtest(
    rebalance_weights: pd.DataFrame,
    prices: pd.DataFrame,
    cost_config: CostConfig | None = None,
    dev_dates: pd.DatetimeIndex | None = None,
) -> BacktestResult:
    """Compute daily gross and net returns from rebalance-date weights.

    Parameters
    ----------
    rebalance_weights : DataFrame indexed by rebalance dates, columns
        are tickers. Weights sum to 1 per date for a fully-invested
        long-only portfolio, but no enforcement here — sub-1 rows are
        allowed (cash residual) and pass through the return computation
        with the appropriate reduced exposure.
    prices : wide daily prices (same tickers).
    cost_config : if None, uses the Phase 0.F defaults (5 + 1 + 2 = 8 bps
        of gross turnover).
    dev_dates : if provided, restricts the output to these dates. Used
        by walk-forward experiments to filter down to the train ∪ val
        window without exposing wfoos / locked_test.
    """
    cfg = cost_config or CostConfig()

    daily_weights = rebalance_weights.reindex(prices.index, method="ffill").shift(1)
    daily_r = prices.pct_change(fill_method=None)
    gross = (daily_weights * daily_r).sum(axis=1, skipna=True)

    first_active = (
        daily_weights.notna().any(axis=1).idxmax()
        if daily_weights.notna().any().any()
        else None
    )
    if first_active is not None:
        gross = gross.loc[gross.index >= first_active]
        daily_weights = daily_weights.loc[daily_weights.index >= first_active]

    # Compute turnover from the DAILY (post-shift) weight trajectory so the
    # cost hits align with the return series. Pre-shift NaN rows are dropped
    # (there are no positions to trade from cash before the first rebalance).
    turnover = turnover_from_weights(daily_weights)
    turnover = turnover.reindex(gross.index).fillna(0.0)

    net = apply_costs(
        gross, turnover,
        spread_bps=cfg.spread_bps,
        commission_bps=cfg.commission_bps,
        slippage_bps=cfg.slippage_bps,
    )

    if dev_dates is not None:
        mask = gross.index.isin(dev_dates)
        gross = gross.loc[mask]
        net = net.loc[mask]
        turnover = turnover.loc[mask]
        daily_weights = daily_weights.loc[mask]

    return BacktestResult(
        gross_returns=gross,
        net_returns=net,
        turnover=turnover,
        weights=daily_weights,
    )
