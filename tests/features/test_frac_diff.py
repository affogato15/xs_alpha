import numpy as np
import pandas as pd
import pytest

from src.features.frac_diff import (
    calibrate_min_d,
    frac_diff,
    frac_diff_log_price,
    frac_diff_weights,
)
from src.leakage.checks import assert_feature_lookback


# ---- weights -------------------------------------------------------------


def test_weights_d1_is_first_difference():
    """For d=1, weights are exactly [1, -1] (with |w_2|=0 → truncated)."""
    w = frac_diff_weights(d=1.0)
    assert w[0] == 1.0
    assert w[1] == -1.0
    assert len(w) == 2


def test_weights_d0_is_identity():
    """For d=0, only w_0=1 survives."""
    w = frac_diff_weights(d=0.0)
    assert len(w) == 1
    assert w[0] == 1.0


def test_weights_first_two_terms():
    """w_0 = 1, w_1 = -d for any d."""
    for d in [0.3, 0.5, 0.7]:
        w = frac_diff_weights(d)
        assert w[0] == 1.0
        assert w[1] == pytest.approx(-d)


def test_weights_truncated_by_threshold():
    """Tighter threshold → longer window."""
    w_loose = frac_diff_weights(d=0.5, threshold=1e-2)
    w_tight = frac_diff_weights(d=0.5, threshold=1e-6)
    assert len(w_tight) > len(w_loose)


def test_weights_rejects_bad_threshold():
    with pytest.raises(ValueError, match="threshold"):
        frac_diff_weights(d=0.5, threshold=0)


# ---- frac_diff -----------------------------------------------------------


def test_frac_diff_d1_equals_first_difference():
    """frac_diff(series, d=1) matches series.diff() up to NaN handling."""
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(0, 1, 50), index=pd.RangeIndex(50))
    fd = frac_diff(s, d=1.0).dropna()
    manual = s.diff().dropna()
    np.testing.assert_allclose(fd.to_numpy(), manual.to_numpy(), atol=1e-12)


def test_frac_diff_d0_equals_input():
    """frac_diff(series, d=0) returns the series (weight = [1])."""
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(0, 1, 50))
    fd = frac_diff(s, d=0.0)
    np.testing.assert_allclose(fd.to_numpy(), s.to_numpy(), atol=1e-12)


def test_frac_diff_nan_propagates():
    """Windows containing NaN return NaN; others compute."""
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(0, 1, 50))
    s.iloc[10] = np.nan
    fd = frac_diff(s, d=0.5, threshold=1e-2)
    # Late positions where the window skips the NaN are finite
    assert fd.dropna().shape[0] > 0
    # Positions where the window overlaps the NaN are NaN
    L = len(np.array([1.0, -0.5, -0.125, -0.0625]))  # rough window size
    assert fd.iloc[10:12].isna().all()


def test_frac_diff_preserves_index():
    s = pd.Series(np.arange(30, dtype=float), index=pd.date_range("2024-01-01", periods=30))
    fd = frac_diff(s, d=0.5, threshold=1e-2)
    assert (fd.index == s.index).all()


def test_frac_diff_is_causal():
    """frac_diff(x, d)[t] uses only x[<=t]."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-02", periods=200, name="date")
    data = pd.DataFrame(
        {"A": np.cumsum(rng.normal(0, 0.01, 200)) + 100},
        index=idx,
    )
    assert_feature_lookback(
        lambda df: frac_diff(df["A"], d=0.5, threshold=1e-3).rename("A"),
        data,
    )


# ---- calibrate_min_d ----------------------------------------------------


def test_calibrate_returns_low_d_for_stationary_series():
    """iid Gaussian is already stationary → smallest grid d passes ADF."""
    rng = np.random.default_rng(0)
    s = pd.Series(rng.standard_normal(500))
    d = calibrate_min_d(s, alpha=0.05)
    assert d <= 0.15   # very small d suffices


def test_calibrate_needs_nontrivial_d_for_random_walk():
    """Random-walk log-price (unit-root by construction) needs d > 0.1."""
    rng = np.random.default_rng(0)
    # Cumulative sum → integrated series (I(1))
    s = pd.Series(np.cumsum(rng.standard_normal(1000)) + 100)
    d = calibrate_min_d(s, alpha=0.05)
    assert 0.05 < d < 1.0


# ---- frac_diff_log_price ------------------------------------------------


def test_frac_diff_log_price_maps_per_ticker_d():
    """Different d per ticker produces different transforms; missing d → NaN."""
    idx = pd.bdate_range("2020-01-02", periods=100)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {
            "A": np.cumprod([100.0] + list(1 + rng.normal(0, 0.01, 99))),
            "B": np.cumprod([100.0] + list(1 + rng.normal(0, 0.01, 99))),
            "MISSING": np.cumprod([100.0] + list(1 + rng.normal(0, 0.01, 99))),
        },
        index=idx,
    )
    d_map = {"A": 0.4, "B": 0.6}
    out = frac_diff_log_price(prices, d_map, threshold=1e-2)
    # A and B have transforms (non-trivial rows), MISSING is all NaN
    assert out["A"].notna().sum() > 0
    assert out["B"].notna().sum() > 0
    assert out["MISSING"].isna().all()
    # Different d → different transform even on same input path
    prices2 = prices.copy()
    prices2["B"] = prices2["A"]
    out2 = frac_diff_log_price(prices2, d_map, threshold=1e-2)
    assert not out2["A"].equals(out2["B"])
