import numpy as np
import pandas as pd
import pytest

from src.portfolio.backtest import BacktestResult, CostConfig, run_portfolio_backtest


def _prices(n: int, tickers: list[str], daily_return: float = 0.001) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    return pd.DataFrame(
        {t: np.cumprod([100.0] + [1 + daily_return] * (n - 1)) for t in tickers},
        index=idx,
    )


def test_backtest_produces_expected_shape():
    prices = _prices(100, ["A", "B"])
    # Rebalance once at start with 50/50
    reb = pd.DataFrame(
        {"A": [0.5], "B": [0.5]},
        index=pd.bdate_range("2020-01-02", periods=1),
    )
    result = run_portfolio_backtest(reb, prices)
    assert isinstance(result, BacktestResult)
    assert isinstance(result.gross_returns, pd.Series)
    assert isinstance(result.net_returns, pd.Series)
    assert isinstance(result.turnover, pd.Series)
    assert isinstance(result.weights, pd.DataFrame)


def test_backtest_shift_one_avoids_same_day_use():
    """Weight formed at time t applies to return at t+1, not t.

    After trimming, the first observation of the result series is the
    FIRST DAY THE PORTFOLIO IS INVESTED — i.e., day 1 of prices when the
    rebalance happened at day 0. Value should be the day-1 return, 0.01.
    """
    prices = _prices(20, ["A"], daily_return=0.01)
    reb = pd.DataFrame(
        {"A": [1.0]}, index=prices.index[[0]]
    )
    result = run_portfolio_backtest(reb, prices)
    # First INVESTED day: return is 0.01
    assert result.gross_returns.iloc[0] == pytest.approx(0.01, abs=1e-9)
    # The result should start at prices.index[1] (day 0 is skipped due to shift)
    assert result.gross_returns.index[0] == prices.index[1]
    # Every subsequent day: also 0.01 (constant daily return)
    assert result.gross_returns.iloc[5] == pytest.approx(0.01, abs=1e-9)


def test_backtest_net_less_than_gross_on_first_deployment():
    """Cash → invested at first rebalance produces turnover 1.0 → non-zero cost drag."""
    prices = _prices(30, ["A", "B"], daily_return=0.001)
    reb = pd.DataFrame(
        {"A": [0.5, 0.5], "B": [0.5, 0.5]},
        index=prices.index[[0, 15]],
    )
    result = run_portfolio_backtest(reb, prices)
    # Net should equal gross except on the day the first deployment cost hits
    diff = (result.gross_returns - result.net_returns).sum()
    assert diff > 0  # some cost was paid


def test_backtest_dev_dates_filter():
    prices = _prices(50, ["A", "B"])
    reb = pd.DataFrame(
        {"A": [0.5], "B": [0.5]}, index=prices.index[[0]]
    )
    dev = prices.index[20:40]
    result = run_portfolio_backtest(reb, prices, dev_dates=dev)
    assert result.gross_returns.index.isin(dev).all()
    assert len(result.gross_returns) <= len(dev)


def test_backtest_custom_cost_config():
    prices = _prices(30, ["A", "B"])
    reb = pd.DataFrame(
        {"A": [0.5], "B": [0.5]}, index=prices.index[[0]]
    )
    # Zero costs → gross == net
    zero_costs = CostConfig(spread_bps=0, commission_bps=0, slippage_bps=0)
    result = run_portfolio_backtest(reb, prices, cost_config=zero_costs)
    pd.testing.assert_series_equal(
        result.gross_returns, result.net_returns, check_names=False
    )


def test_backtest_monthly_rebalance_matches_manual():
    """Reindex + shift(1) → daily weights carry monthly rebalance forward."""
    prices = _prices(50, ["A"], daily_return=0.001)
    # Two rebalances 20 days apart
    reb = pd.DataFrame(
        {"A": [1.0, 0.0]},
        index=[prices.index[0], prices.index[20]],
    )
    result = run_portfolio_backtest(reb, prices)
    # Between the two rebalances, weight is 1.0 → return = 0.001
    # After position 21+, weight is 0 → return = 0
    # Position 0 is shift-out (NaN)
    assert result.gross_returns.iloc[5] == pytest.approx(0.001, abs=1e-9)
    # After the second rebalance, positions should have 0 return
    tail = result.gross_returns.iloc[25:]
    assert (tail.abs() < 1e-9).all()
