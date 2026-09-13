import numpy as np
import pandas as pd
import pytest

from src.costs import (
    DEFAULT_COMMISSION_BPS,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_SPREAD_BPS,
    apply_costs,
    cost_from_turnover,
    total_cost_bps,
    turnover_from_weights,
)


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=n, name="date")


# ---- total_cost_bps ------------------------------------------------------


def test_total_cost_bps_defaults():
    assert total_cost_bps() == pytest.approx(
        DEFAULT_SPREAD_BPS + DEFAULT_COMMISSION_BPS + DEFAULT_SLIPPAGE_BPS
    )


def test_total_cost_bps_rejects_negative():
    with pytest.raises(ValueError, match="spread_bps"):
        total_cost_bps(spread_bps=-1)
    with pytest.raises(ValueError, match="commission_bps"):
        total_cost_bps(commission_bps=-0.5)
    with pytest.raises(ValueError, match="slippage_bps"):
        total_cost_bps(slippage_bps=-2)


# ---- turnover_from_weights -----------------------------------------------


def test_turnover_initial_deployment_out_of_cash():
    """Going from all-zero pre-history to a fully invested portfolio yields
    turnover 1.0 in the first period."""
    weights = pd.DataFrame(
        {"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=_dates(2)
    )
    t = turnover_from_weights(weights)
    assert t.iloc[0] == pytest.approx(1.0)
    assert t.iloc[1] == pytest.approx(0.0)


def test_turnover_full_rotation_is_two():
    """Liquidate all of A and buy an equal amount of B."""
    weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=_dates(2)
    )
    t = turnover_from_weights(weights)
    # period 0: 100% deployment
    assert t.iloc[0] == pytest.approx(1.0)
    # period 1: sold 1.0 A and bought 1.0 B → gross turnover 2.0
    assert t.iloc[1] == pytest.approx(2.0)


def test_turnover_partial_rebalance():
    weights = pd.DataFrame(
        {"A": [0.6, 0.4], "B": [0.4, 0.6]}, index=_dates(2)
    )
    t = turnover_from_weights(weights)
    # period 1: |0.4-0.6| + |0.6-0.4| = 0.4
    assert t.iloc[1] == pytest.approx(0.4)


def test_turnover_no_change_is_zero():
    weights = pd.DataFrame(
        {"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=_dates(3)
    )
    t = turnover_from_weights(weights)
    assert t.iloc[1] == 0.0
    assert t.iloc[2] == 0.0


def test_turnover_nan_treated_as_zero():
    weights = pd.DataFrame(
        {"A": [0.5, float("nan")], "B": [0.5, 1.0]}, index=_dates(2)
    )
    t = turnover_from_weights(weights)
    # period 1: |0 - 0.5| + |1 - 0.5| = 1.0
    assert t.iloc[1] == pytest.approx(1.0)


# ---- cost_from_turnover --------------------------------------------------


def test_zero_turnover_is_zero_cost():
    turnover = pd.Series([0.0, 0.0, 0.0], index=_dates(3))
    cost = cost_from_turnover(turnover)
    assert (cost == 0.0).all()


def test_hundred_percent_turnover_with_defaults():
    """100% turnover × (5+1+2)/10_000 = 0.0008."""
    turnover = pd.Series([1.0], index=_dates(1))
    cost = cost_from_turnover(turnover)
    assert cost.iloc[0] == pytest.approx(8.0 / 10_000.0)


def test_cost_scales_linearly_with_turnover():
    turnover = pd.Series([0.0, 0.5, 1.0, 2.0], index=_dates(4))
    cost = cost_from_turnover(turnover, spread_bps=10, commission_bps=0, slippage_bps=0)
    np.testing.assert_allclose(cost.values, [0.0, 0.0005, 0.001, 0.002])


def test_cost_components_additive():
    turnover = pd.Series([1.0], index=_dates(1))
    c_all = cost_from_turnover(turnover, spread_bps=3, commission_bps=2, slippage_bps=5).iloc[0]
    c_s = cost_from_turnover(turnover, spread_bps=3, commission_bps=0, slippage_bps=0).iloc[0]
    c_c = cost_from_turnover(turnover, spread_bps=0, commission_bps=2, slippage_bps=0).iloc[0]
    c_p = cost_from_turnover(turnover, spread_bps=0, commission_bps=0, slippage_bps=5).iloc[0]
    assert c_all == pytest.approx(c_s + c_c + c_p)


# ---- apply_costs ---------------------------------------------------------


def test_apply_costs_subtracts_expected_drag():
    idx = _dates(3)
    returns = pd.Series([0.01, 0.02, -0.005], index=idx)
    turnover = pd.Series([1.0, 0.0, 0.5], index=idx)
    adjusted = apply_costs(returns, turnover)
    expected = returns - pd.Series(
        [8.0 / 10_000.0, 0.0, 4.0 / 10_000.0], index=idx
    )
    pd.testing.assert_series_equal(adjusted, expected, check_names=False)


def test_apply_costs_requires_aligned_index():
    r = pd.Series([0.01, 0.02], index=_dates(2))
    t = pd.Series([1.0, 0.0], index=_dates(2, )[::-1])  # reversed order
    with pytest.raises(ValueError, match="same index"):
        apply_costs(r, t)


def test_apply_costs_end_to_end_from_weights():
    """Sanity: weights → turnover → cost → adjusted returns."""
    idx = _dates(3)
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=idx)
    returns = pd.Series([0.01, 0.02, -0.005], index=idx)

    turnover = turnover_from_weights(weights)
    adjusted = apply_costs(returns, turnover)

    # Only period 0 has cost (initial deployment); other two are cost-free.
    assert adjusted.iloc[0] == pytest.approx(0.01 - 8.0 / 10_000.0)
    assert adjusted.iloc[1] == pytest.approx(0.02)
    assert adjusted.iloc[2] == pytest.approx(-0.005)
