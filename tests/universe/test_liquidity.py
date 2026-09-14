from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.universe.liquidity import (
    DEFAULT_MIN_ADV_USD,
    avg_dollar_volume,
    liquid_tickers_at,
    liquidity_mask,
)
from src.universe.pit import get_universe


def _wide(rows: dict[str, list[float]], start="2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(next(iter(rows.values()))), name="date")
    return pd.DataFrame(rows, index=idx)


# ---- avg_dollar_volume --------------------------------------------------


def test_adv_matches_manual_formula():
    prices = _wide({"A": [10, 11, 12, 13, 14]})
    volume = _wide({"A": [1_000, 2_000, 3_000, 4_000, 5_000]})
    adv = avg_dollar_volume(prices, volume, lookback=3)
    # Position 0-1: NaN (need 3 obs)
    # Position 2: (10*1000 + 11*2000 + 12*3000) / 3 = 68_000 / 3
    assert pd.isna(adv.iloc[0, 0])
    assert pd.isna(adv.iloc[1, 0])
    assert adv.iloc[2, 0] == pytest.approx((10_000 + 22_000 + 36_000) / 3)


def test_adv_requires_aligned_inputs():
    prices = _wide({"A": [10, 11]})
    volume = pd.DataFrame({"A": [1000, 2000]}, index=pd.bdate_range("2020-01-02", periods=2))
    with pytest.raises(ValueError, match="date index"):
        avg_dollar_volume(prices, volume)


def test_adv_rejects_bad_lookback():
    prices = _wide({"A": [10]})
    volume = _wide({"A": [1000]})
    with pytest.raises(ValueError, match="lookback"):
        avg_dollar_volume(prices, volume, lookback=0)


# ---- liquidity_mask -----------------------------------------------------


def test_mask_true_when_both_conditions_met():
    n = 30
    prices = _wide({"HIGH": [100.0] * n, "LOW": [2.0] * n})
    volume = _wide({"HIGH": [1_000_000] * n, "LOW": [1_000_000] * n})
    m = liquidity_mask(prices, volume, min_adv_usd=1e7, min_price=5.0, lookback=20)
    tail = m.iloc[-1]  # after warmup, mask is fully populated
    assert bool(tail["HIGH"]) is True    # $100 * 1M = $100M >> $10M threshold
    assert bool(tail["LOW"]) is False    # fails min_price


def test_mask_false_when_adv_below_threshold():
    n = 30
    prices = _wide({"THIN": [100.0] * n})
    volume = _wide({"THIN": [10_000] * n})  # $1M ADV, below $10M threshold
    m = liquidity_mask(prices, volume, min_adv_usd=1e7, min_price=5.0, lookback=20)
    assert bool(m.iloc[-1, 0]) is False


def test_mask_warmup_rows_are_false():
    n = 30
    prices = _wide({"A": [100.0] * n})
    volume = _wide({"A": [1_000_000] * n})
    m = liquidity_mask(prices, volume, min_adv_usd=1e7, min_price=5.0, lookback=20)
    # First 19 rows have not enough history for the rolling mean
    assert not m.iloc[:19, 0].any()
    assert m.iloc[19:, 0].all()


def test_mask_nan_produces_false():
    n = 30
    prices = _wide({"A": [100.0] * n})
    volume = _wide({"A": [1_000_000] * n})
    prices.iloc[15, 0] = float("nan")  # one bad row
    m = liquidity_mask(prices, volume, min_adv_usd=1e7, min_price=5.0, lookback=20)
    # The bad row and the next 19 rolling-window rows are False
    assert not bool(m.iloc[15, 0])


# ---- liquid_tickers_at --------------------------------------------------


def test_liquid_tickers_at_returns_sorted_true_columns():
    idx = pd.bdate_range("2024-01-02", periods=3, name="date")
    m = pd.DataFrame(
        {"A": [True, True, False], "B": [False, True, True], "C": [True, False, True]},
        index=idx,
    )
    assert liquid_tickers_at(m, idx[0]) == ["A", "C"]
    assert liquid_tickers_at(m, idx[1]) == ["A", "B"]
    assert liquid_tickers_at(m, idx[2]) == ["B", "C"]


def test_liquid_tickers_at_forward_fills_on_missing_date():
    idx = pd.bdate_range("2024-01-02", periods=3, name="date")
    m = pd.DataFrame({"A": [True, False, True]}, index=idx)
    # Query a weekend date between idx[0] and idx[1]
    assert liquid_tickers_at(m, "2024-01-06") == ["A"]  # uses idx[0]'s row


def test_liquid_tickers_at_before_all_data():
    m = pd.DataFrame({"A": [True]}, index=pd.bdate_range("2024-01-02", periods=1, name="date"))
    assert liquid_tickers_at(m, "2020-01-01") == []


# ---- get_universe integration ------------------------------------------


def _tiny_membership():
    return pd.DataFrame(
        {"ticker": ["A", "B", "C"], "in_date": ["", "", ""], "out_date": ["", "", ""]}
    )


def test_get_universe_intersects_liquid_tickers():
    result = get_universe(
        date(2024, 6, 1),
        membership=_tiny_membership(),
        liquid_tickers=["A", "C", "SOMETHING_ELSE"],
    )
    assert result == ["A", "C"]


def test_get_universe_liquid_tickers_none_is_default_off():
    unfiltered = get_universe(date(2024, 6, 1), membership=_tiny_membership())
    assert unfiltered == ["A", "B", "C"]


# ---- Sanity check on real S&P 500 data --------------------------------


def test_default_filter_passes_most_sp500_members_on_a_typical_date():
    """Acceptance: on the real cached S&P 500 universe, the default liquidity
    filter passes essentially every member that *has data available*. Members
    with empty cache (typically delisted names yfinance no longer serves) are
    correctly rejected by the filter but are excluded from the denominator —
    they represent a separate data-availability issue, not filter tightness."""
    from datetime import date

    from src.data.ohlcv import OHLCV_DIR, get_ohlcv

    if not OHLCV_DIR.exists() or len(list(OHLCV_DIR.glob("*.parquet"))) < 100:
        pytest.skip("OHLCV cache not warmed for the full universe")

    as_of = date(2023, 6, 15)
    lookback_start = date(2023, 4, 1)

    members = get_universe(as_of)
    long_df = get_ohlcv(members, lookback_start, as_of)
    if long_df.empty:
        pytest.skip("no OHLCV data for the sample date")

    prices = long_df.pivot(index="date", columns="ticker", values="close").sort_index()
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()

    mask = liquidity_mask(prices, volume)
    liquid = set(liquid_tickers_at(mask, as_of))

    # Denominator: members that have valid price+volume on `as_of`
    with_data = {
        t for t in members
        if t in prices.columns
        and not pd.isna(prices.loc[pd.Timestamp(as_of), t])
        and not pd.isna(volume.loc[pd.Timestamp(as_of), t])
    }
    pass_rate = len(with_data & liquid) / max(len(with_data), 1)
    assert pass_rate > 0.99, (
        f"default filter pass rate on S&P 500 members with data = {pass_rate:.2%} "
        f"({len(with_data & liquid)}/{len(with_data)}), expected >99%"
    )
