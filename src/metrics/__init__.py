"""Metrics for cross-sectional ranking and portfolio evaluation.

Cross-section (`cross_section.py`):
    rank_ic, top_decile_minus_universe

Portfolio (`portfolio.py`):
    sharpe, sortino, calmar, max_drawdown, time_to_recovery, deflated_sharpe

Deferred to Phase 5 (probabilistic modelling):
    pinball_loss, crps, coverage_calibration
"""

from src.metrics.cross_section import RankICResult, rank_ic, top_decile_minus_universe
from src.metrics.portfolio import (
    calmar,
    deflated_sharpe,
    max_drawdown,
    sharpe,
    sortino,
    time_to_recovery,
)

__all__ = [
    "RankICResult",
    "calmar",
    "deflated_sharpe",
    "max_drawdown",
    "rank_ic",
    "sharpe",
    "sortino",
    "time_to_recovery",
    "top_decile_minus_universe",
]
