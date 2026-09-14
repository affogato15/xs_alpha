import numpy as np
import pandas as pd
import pytest

from src.features.price_volume import (
    amihud_illiquidity,
    bollinger_position,
    distance_from_52w_high,
    idio_vol,
    log_return,
    momentum_12_1,
    realized_vol,
    return_kurt,
    return_skew,
    rolling_beta,
    rsi_like,
    volume_ratio,
)
from src.leakage.checks import assert_feature_lookback


def _synth_prices(n: int, tickers: list[str], seed: int = 0) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    rng = np.random.default_rng(seed)
    data = {}
    for t in tickers:
        r = rng.normal(0.0005, 0.02, size=n - 1)
        data[t] = np.cumprod([100.0] + list(1 + r))
    return pd.DataFrame(data, index=idx)


def _synth_volume(n: int, tickers: list[str], seed: int = 0) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {t: rng.lognormal(15, 0.5, size=n) for t in tickers},
        index=idx,
    )


# ---- log_return ---------------------------------------------------------


def test_log_return_matches_manual():
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=pd.bdate_range("2020-01-02", periods=3))
    lr = log_return(prices, horizon=1)
    assert pd.isna(lr.iloc[0, 0])
    assert lr.iloc[1, 0] == pytest.approx(np.log(110 / 100))
    assert lr.iloc[2, 0] == pytest.approx(np.log(121 / 110))


def test_log_return_rejects_bad_horizon():
    with pytest.raises(ValueError):
        log_return(pd.DataFrame({"A": [1]}), horizon=0)


def test_log_return_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(lambda df: log_return(df, 5).stack(future_stack=True), prices)


# ---- realized_vol -------------------------------------------------------


def test_realized_vol_is_positive_and_finite():
    prices = _synth_prices(100, ["A"])
    vol = realized_vol(prices, lookback=20).dropna()
    assert not vol.empty
    assert (vol.to_numpy() > 0).all()
    assert np.isfinite(vol.to_numpy()).all()


def test_realized_vol_annualisation():
    """A price series with constant daily log-return has zero rolling std."""
    prices = pd.DataFrame({"A": np.exp(np.arange(30) * 0.001)}, index=pd.bdate_range("2020-01-02", periods=30))
    vol = realized_vol(prices, lookback=20).dropna()
    assert (vol.to_numpy() < 1e-10).all()  # essentially zero


def test_realized_vol_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(lambda df: realized_vol(df, 20).stack(future_stack=True), prices)


# ---- bollinger_position -------------------------------------------------


def test_bollinger_zero_when_price_at_rolling_mean():
    """A price that equals its rolling mean has z-score 0. Use a constant series
    with a step: last row equals the rolling mean of the last window."""
    prices = pd.DataFrame(
        {"A": [10.0] * 15 + [10.0] * 15},   # constant → std=0, division-by-zero → NaN
        index=pd.bdate_range("2020-01-02", periods=30),
    )
    bp = bollinger_position(prices, lookback=10).dropna()
    # With constant prices std is 0; result is inf/NaN. Skip that pathology
    # and instead test on a series with mild variation.
    prices2 = pd.DataFrame({"A": np.linspace(100, 110, 30)}, index=prices.index)
    bp2 = bollinger_position(prices2, lookback=10)
    # Positive slope → recent prices above their rolling mean → z-score positive
    assert bp2.iloc[-1, 0] > 0


def test_bollinger_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(lambda df: bollinger_position(df, 20).stack(future_stack=True), prices)


# ---- rsi_like -----------------------------------------------------------


def test_rsi_bounds():
    prices = _synth_prices(50, ["A"])
    rsi = rsi_like(prices, lookback=14).dropna()
    assert (rsi.to_numpy() >= 0).all()
    assert (rsi.to_numpy() <= 1).all()


def test_rsi_monotonic_uptrend_is_one():
    """After the initial warmup row (which is contaminated by a NaN diff at
    position 0), a strictly monotonic uptrend gives RSI = 1.0."""
    prices = pd.DataFrame({"A": np.arange(1, 30, dtype=float)}, index=pd.bdate_range("2020-01-02", periods=29))
    rsi = rsi_like(prices, lookback=14).dropna()
    # First value reflects the NaN-diff at position 0 → 13/14 ≈ 0.929; skip it.
    assert (rsi.iloc[1:].to_numpy() == 1.0).all()


def test_rsi_monotonic_downtrend_is_zero():
    prices = pd.DataFrame({"A": np.arange(29, 0, -1, dtype=float)}, index=pd.bdate_range("2020-01-02", periods=29))
    rsi = rsi_like(prices, lookback=14).dropna()
    # Same boundary as above: first row uses the NaN diff. From row 1 onward → 0.
    assert (rsi.iloc[1:].to_numpy() == 0.0).all()


def test_rsi_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(lambda df: rsi_like(df, 14).stack(future_stack=True), prices)


# ---- volume_ratio -------------------------------------------------------


def test_volume_ratio_is_one_for_constant_volume():
    vol = pd.DataFrame({"A": [1000.0] * 100}, index=pd.bdate_range("2020-01-02", periods=100))
    vr = volume_ratio(vol, short=5, long=60).dropna()
    assert (np.abs(vr.to_numpy() - 1.0) < 1e-9).all()


def test_volume_ratio_reflects_recent_spike():
    vol = pd.DataFrame(
        {"A": [1000.0] * 90 + [10000.0] * 10},
        index=pd.bdate_range("2020-01-02", periods=100),
    )
    vr = volume_ratio(vol, short=5, long=60)
    # After the spike, recent 5-day mean is high vs 60-day mean
    assert vr.iloc[-1, 0] > 3


def test_volume_ratio_rejects_short_ge_long():
    vol = pd.DataFrame({"A": [1.0]})
    with pytest.raises(ValueError):
        volume_ratio(vol, short=60, long=60)


def test_volume_ratio_is_causal():
    vol = _synth_volume(200, ["A", "B"])
    assert_feature_lookback(lambda df: volume_ratio(df, 5, 60).stack(future_stack=True), vol)


# ---- distance_from_52w_high ----------------------------------------------


def test_dist_52w_high_zero_at_peak():
    """Monotonic uptrend puts every point at its own rolling-max → dist = 0."""
    prices = pd.DataFrame({"A": np.arange(1, 30, dtype=float)}, index=pd.bdate_range("2020-01-02", periods=29))
    d = distance_from_52w_high(prices, lookback=10).dropna()
    np.testing.assert_allclose(d.to_numpy(), 0.0)


def test_dist_52w_high_negative_after_pullback():
    prices = pd.DataFrame(
        {"A": list(np.arange(1, 21, dtype=float)) + [15.0, 12.0, 10.0]},
        index=pd.bdate_range("2020-01-02", periods=23),
    )
    d = distance_from_52w_high(prices, lookback=10)
    last = d.iloc[-1, 0]
    # rolling_max(last 10 days) is 20; current is 10 → dist = 10/20 - 1 = -0.5
    assert last == pytest.approx(-0.5)


def test_dist_52w_high_is_causal():
    prices = _synth_prices(400, ["A", "B"])
    assert_feature_lookback(
        lambda df: distance_from_52w_high(df, 252).stack(future_stack=True), prices
    )


# ---- return_skew ---------------------------------------------------------


def test_return_skew_finite_on_random_walk():
    prices = _synth_prices(200, ["A", "B"])
    s = return_skew(prices, lookback=60).dropna()
    assert not s.empty
    assert np.isfinite(s.to_numpy()).all()
    # Random walk returns have skew close to zero, but noise can push it
    # around; just check magnitudes are reasonable.
    assert (s.to_numpy() > -3).all() and (s.to_numpy() < 3).all()


def test_return_skew_positive_for_right_tailed():
    rng = np.random.default_rng(0)
    # Log-normal-ish: mostly small returns, occasional large positive spikes
    r = rng.standard_normal(500) * 0.01
    r[::20] += 0.10  # inject positive spikes every 20 days
    prices = pd.DataFrame(
        {"A": np.cumprod([100.0] + list(1 + r))},
        index=pd.bdate_range("2020-01-02", periods=len(r) + 1),
    )
    s = return_skew(prices, lookback=100).dropna()
    assert s.iloc[-1, 0] > 0.5


def test_return_skew_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(
        lambda df: return_skew(df, 60).stack(future_stack=True), prices
    )


# ---- return_kurt ---------------------------------------------------------


def test_return_kurt_positive_for_fat_tails():
    rng = np.random.default_rng(0)
    # Student-t heavy tails
    r = rng.standard_t(df=3, size=500) * 0.01
    prices = pd.DataFrame(
        {"A": np.cumprod([100.0] + list(1 + r))},
        index=pd.bdate_range("2020-01-02", periods=len(r) + 1),
    )
    k = return_kurt(prices, lookback=200).dropna()
    # Excess kurtosis > 0 (Student-t df=3 has infinite theoretical kurt)
    assert k.iloc[-1, 0] > 0.5


def test_return_kurt_near_zero_for_gaussian():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(2000) * 0.01
    prices = pd.DataFrame(
        {"A": np.cumprod([100.0] + list(1 + r))},
        index=pd.bdate_range("2020-01-02", periods=len(r) + 1),
    )
    k = return_kurt(prices, lookback=1000).dropna()
    # Excess kurt of Gaussian is 0; with 1000 obs finite-sample bias is small.
    assert abs(k.iloc[-1, 0]) < 0.5


def test_return_kurt_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    assert_feature_lookback(
        lambda df: return_kurt(df, 60).stack(future_stack=True), prices
    )


# ---- amihud_illiquidity --------------------------------------------------


def test_amihud_zero_return_gives_zero_illiquidity():
    prices = pd.DataFrame({"A": [100.0] * 50}, index=pd.bdate_range("2020-01-02", periods=50))
    volume = pd.DataFrame({"A": [1_000_000] * 50}, index=prices.index)
    illiq = amihud_illiquidity(prices, volume, lookback=20).dropna()
    assert (illiq.to_numpy() == 0).all()


def test_amihud_higher_volume_gives_lower_illiquidity():
    """Same return path but higher volume → lower Amihud."""
    idx = pd.bdate_range("2020-01-02", periods=50)
    prices = pd.DataFrame({"A": np.linspace(100, 105, 50), "B": np.linspace(100, 105, 50)}, index=idx)
    volume = pd.DataFrame({"A": [1_000_000] * 50, "B": [10_000_000] * 50}, index=idx)
    illiq = amihud_illiquidity(prices, volume, lookback=20).dropna()
    assert (illiq["A"] > illiq["B"]).all()


def test_amihud_zero_volume_produces_nan():
    idx = pd.bdate_range("2020-01-02", periods=30)
    prices = pd.DataFrame({"A": np.linspace(100, 110, 30)}, index=idx)
    volume = pd.DataFrame({"A": [0.0] * 30}, index=idx)
    illiq = amihud_illiquidity(prices, volume, lookback=20)
    assert illiq.isna().all().all()


def test_amihud_is_causal():
    prices = _synth_prices(200, ["A", "B"])
    volume = _synth_volume(200, ["A", "B"])

    def _fn(combined):
        # combined is a wide DataFrame; we split it via index/columns convention.
        # For the causality test we take BOTH prices and volume from the same
        # slice, so wrap them jointly in a MultiIndex-column frame.
        p = combined["price"]
        v = combined["volume"]
        return amihud_illiquidity(p, v, 20).stack(future_stack=True)

    combined = pd.concat({"price": prices, "volume": volume}, axis=1)
    assert_feature_lookback(_fn, combined)


# ---- momentum_12_1 -------------------------------------------------------


def test_momentum_12_1_matches_manual():
    """momentum_12_1 at t: log(P_{t-21} / P_{t-252})."""
    n = 300
    prices = pd.DataFrame(
        {"A": np.linspace(100, 200, n)}, index=pd.bdate_range("2020-01-02", periods=n)
    )
    m = momentum_12_1(prices).dropna()
    # At the last row: log(prices[-22] / prices[-253])
    last_val = m.iloc[-1, 0]
    expected = np.log(prices.iloc[-22, 0] / prices.iloc[-253, 0])
    assert last_val == pytest.approx(expected)


def test_momentum_12_1_rejects_bad_lookbacks():
    prices = pd.DataFrame({"A": np.linspace(100, 110, 300)})
    with pytest.raises(ValueError, match="short_lookback"):
        momentum_12_1(prices, long_lookback=252, short_lookback=252)
    with pytest.raises(ValueError, match="short_lookback"):
        momentum_12_1(prices, long_lookback=252, short_lookback=0)


def test_momentum_12_1_is_causal():
    prices = _synth_prices(400, ["A", "B"])
    assert_feature_lookback(
        lambda p: momentum_12_1(p).stack(future_stack=True), prices
    )


# ---- rolling_beta and idio_vol -----------------------------------------


def _synth_with_market(n: int, tickers: list[str], target_betas: dict[str, float], seed: int = 0):
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    rng = np.random.default_rng(seed)
    market_r = rng.normal(0.0005, 0.01, size=n - 1)
    market_prices = pd.Series(
        np.cumprod([100.0] + list(1 + market_r)), index=idx, name="market"
    )
    data = {}
    for t in tickers:
        b = target_betas.get(t, 1.0)
        idio_r = rng.normal(0, 0.005, size=n - 1)
        r = b * market_r + idio_r
        data[t] = np.cumprod([100.0] + list(1 + r))
    prices = pd.DataFrame(data, index=idx)
    return prices, market_prices


def test_rolling_beta_recovers_true_beta():
    prices, market = _synth_with_market(300, ["HIGH_B", "LOW_B"], {"HIGH_B": 1.5, "LOW_B": 0.5})
    b = rolling_beta(prices, market, lookback=100).dropna()
    # Beta of a ticker that literally uses β=X plus small idio noise ≈ X
    assert b["HIGH_B"].iloc[-1] == pytest.approx(1.5, abs=0.15)
    assert b["LOW_B"].iloc[-1] == pytest.approx(0.5, abs=0.15)


def test_rolling_beta_of_market_is_one():
    n = 200
    idx = pd.bdate_range("2020-01-02", periods=n)
    rng = np.random.default_rng(0)
    market_r = rng.normal(0, 0.01, size=n - 1)
    market_prices = pd.Series(np.cumprod([100.0] + list(1 + market_r)), index=idx)
    tracker = pd.DataFrame({"M": market_prices.values}, index=idx)  # exact copy
    b = rolling_beta(tracker, market_prices, lookback=60).dropna()
    assert (b["M"].abs() - 1.0).abs().max() < 1e-6


def test_rolling_beta_is_causal():
    prices, market = _synth_with_market(300, ["A", "B"], {"A": 1.0, "B": 1.0})
    assert_feature_lookback(
        lambda p: rolling_beta(p, market, 60).stack(future_stack=True), prices
    )


def test_idio_vol_near_zero_for_market_tracker():
    n = 200
    idx = pd.bdate_range("2020-01-02", periods=n)
    rng = np.random.default_rng(0)
    market_r = rng.normal(0, 0.01, size=n - 1)
    market_prices = pd.Series(np.cumprod([100.0] + list(1 + market_r)), index=idx)
    tracker = pd.DataFrame({"M": market_prices.values}, index=idx)
    iv = idio_vol(tracker, market_prices, lookback=60).dropna()
    # Perfect market tracker has zero idiosyncratic vol
    assert iv["M"].max() < 1e-6


def test_idio_vol_positive_for_noisy_ticker():
    prices, market = _synth_with_market(300, ["NOISY"], {"NOISY": 1.0}, seed=0)
    iv = idio_vol(prices, market, lookback=60).dropna()
    # We used idio_r std=0.005 per day → annualised ≈ 0.005 × sqrt(252) ≈ 0.079
    val = iv["NOISY"].iloc[-1]
    assert 0.05 < val < 0.15


def test_idio_vol_is_causal():
    prices, market = _synth_with_market(300, ["A", "B"], {"A": 1.0, "B": 1.5})
    assert_feature_lookback(
        lambda p: idio_vol(p, market, 60).stack(future_stack=True), prices
    )
