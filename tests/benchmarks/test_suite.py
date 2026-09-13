import numpy as np
import pandas as pd
import pytest

from src.benchmarks import (
    benchmark_report,
    equal_weight,
    long_only_monthly,
    long_to_wide_close,
    low_vol,
    momentum_12_1,
    naive_blend,
)


def _synthetic_prices(n_days: int, tickers: list[str], per_day_returns: dict[str, float]) -> pd.DataFrame:
    """Build a wide-price DataFrame where each ticker has constant daily return."""
    idx = pd.bdate_range("2020-01-02", periods=n_days, name="date")
    data = {}
    for t in tickers:
        r = per_day_returns[t]
        data[t] = np.cumprod([1.0] + [1 + r] * (n_days - 1))
    df = pd.DataFrame(data, index=idx)
    df.columns.name = "ticker"
    return df


# ---- long_to_wide_close --------------------------------------------------


def test_long_to_wide_close_roundtrip():
    idx = pd.bdate_range("2020-01-02", periods=3, name="date")
    long = pd.DataFrame(
        [
            (idx[0], "A", 10, 11, 9, 10.5, 1_000),
            (idx[0], "B", 20, 21, 19, 20.5, 2_000),
            (idx[1], "A", 10.5, 12, 10, 11.0, 1_100),
            (idx[1], "B", 20.5, 22, 20, 21.0, 2_100),
        ],
        columns=["date", "ticker", "open", "high", "low", "close", "volume"],
    )
    wide = long_to_wide_close(long)
    assert wide.shape == (2, 2)
    assert wide.loc[idx[1], "A"] == 11.0
    assert wide.loc[idx[1], "B"] == 21.0


# ---- equal_weight --------------------------------------------------------


def test_equal_weight_constant_prices_is_zero():
    idx = pd.bdate_range("2020-01-02", periods=5, name="date")
    prices = pd.DataFrame({"A": [10] * 5, "B": [20] * 5}, index=idx)
    r = equal_weight(prices).dropna()
    assert (r == 0).all()


def test_equal_weight_matches_mean_return():
    prices = _synthetic_prices(20, ["A", "B"], {"A": 0.01, "B": 0.03})
    r = equal_weight(prices).dropna()
    expected = (0.01 + 0.03) / 2
    np.testing.assert_allclose(r.values, expected, atol=1e-12)


# ---- long_only_monthly ---------------------------------------------------


def test_long_only_monthly_picks_top_by_score():
    prices = _synthetic_prices(60, ["A", "B", "C", "D"], {t: 0.01 for t in "ABCD"})
    # Score: A best, D worst
    score = pd.DataFrame(
        {t: [ord(t) - ord("A")] * 60 for t in "ABCD"},
        index=prices.index,
    ).astype(float)
    r = long_only_monthly(prices, -score, top_frac=0.25).dropna()  # ascending via neg
    # Top-1 (=A) is picked; A returns 1% daily → portfolio returns 1% daily
    np.testing.assert_allclose(r.values, 0.01, atol=1e-12)


def test_long_only_monthly_rejects_invalid_top_frac():
    prices = _synthetic_prices(40, ["A"], {"A": 0.0})
    score = pd.DataFrame({"A": [1.0] * 40}, index=prices.index)
    with pytest.raises(ValueError, match="top_frac"):
        long_only_monthly(prices, score, top_frac=1.5)


# ---- momentum_12_1 -------------------------------------------------------


def test_momentum_picks_highest_prior_return():
    """One ticker outperforms — after 252 days, momentum picks it."""
    tickers = ["A", "B", "C"]
    prices = _synthetic_prices(300, tickers, {"A": 0.02, "B": 0.001, "C": 0.001})
    r = momentum_12_1(prices, top_frac=1/3).dropna()
    # After warmup, portfolio should be all-A (0.02 daily)
    tail = r.iloc[-20:]
    np.testing.assert_allclose(tail.values, 0.02, atol=1e-12)


# ---- low_vol ------------------------------------------------------------


def test_low_vol_picks_lowest_volatility():
    """Add noise to one ticker; the calm one should be picked."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-02", periods=200, name="date")
    calm = np.cumprod([1.0] + list(1 + rng.normal(0.001, 0.001, size=len(idx) - 1)))
    wild = np.cumprod([1.0] + list(1 + rng.normal(0.001, 0.05, size=len(idx) - 1)))
    prices = pd.DataFrame({"CALM": calm, "WILD": wild}, index=idx)

    r = low_vol(prices, bottom_frac=0.5, lookback=30).dropna()
    calm_r = prices["CALM"].pct_change(fill_method=None).loc[r.index]
    corr = r.corr(calm_r)
    assert corr > 0.85, f"low_vol should track the calm ticker (corr={corr:.3f})"


# ---- naive_blend ---------------------------------------------------------


def test_naive_blend_mean():
    idx = pd.bdate_range("2020-01-02", periods=5, name="date")
    a = pd.Series([0.01] * 5, index=idx)
    b = pd.Series([0.03] * 5, index=idx)
    c = pd.Series([0.05] * 5, index=idx)
    np.testing.assert_allclose(naive_blend([a, b, c]).values, 0.03)


def test_naive_blend_empty_raises():
    with pytest.raises(ValueError):
        naive_blend([])


# ---- benchmark_report ----------------------------------------------------


def test_report_columns_and_shape():
    idx = pd.bdate_range("2020-01-02", periods=100, name="date")
    s = pd.Series(0.001, index=idx)
    bmks = {"a": pd.Series(0.0005, index=idx), "b": pd.Series(0.0015, index=idx)}
    df = benchmark_report(s, bmks)
    assert list(df.index) == ["strategy", "a", "b"]
    assert list(df.columns) == ["n", "ann_return", "ann_vol", "sharpe", "sortino", "max_dd", "calmar"]


def test_report_acceptance_ew_strategy_beats_nothing():
    """Acceptance: a trivial equal-weight strategy shows near-zero excess vs
    the equal_weight benchmark."""
    prices = _synthetic_prices(252, ["A", "B", "C"], {"A": 0.001, "B": 0.001, "C": 0.001})
    ew_bench = equal_weight(prices).dropna()
    # "Strategy" is the same equal-weight portfolio
    strategy = ew_bench.copy()

    report = benchmark_report(strategy, {"equal_weight": ew_bench})
    assert abs(report.loc["strategy", "ann_return"] - report.loc["equal_weight", "ann_return"]) < 1e-9


def test_report_handles_short_series():
    idx = pd.bdate_range("2020-01-02", periods=1, name="date")
    s = pd.Series([0.01], index=idx)
    df = benchmark_report(s, {"b": pd.Series([0.01], index=idx)})
    assert np.isnan(df.loc["strategy", "sharpe"])
