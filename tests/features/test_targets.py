from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.features.targets import (
    DEFAULT_HORIZONS,
    build_targets,
    cached_targets_path,
    forward_excess_return,
    pit_membership_matrix,
    target_spec_hash,
)
from src.leakage.checks import assert_feature_lookback


def _prices(n: int, tickers: list[str], seed: int = 0) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {t: np.cumprod([100.0] + list(1 + rng.normal(0.0005, 0.02, size=n - 1))) for t in tickers},
        index=idx,
    )


# ---- forward_excess_return -----------------------------------------------


def test_target_zero_when_everyone_moves_together():
    """If all tickers have identical returns, forward excess is zero everywhere."""
    idx = pd.bdate_range("2020-01-02", periods=30)
    prices = pd.DataFrame({"A": np.linspace(100, 110, 30), "B": np.linspace(200, 220, 30),
                            "C": np.linspace(50, 55, 30), "D": np.linspace(10, 11, 30),
                            "E": np.linspace(20, 22, 30), "F": np.linspace(30, 33, 30),
                            "G": np.linspace(40, 44, 30), "H": np.linspace(80, 88, 30),
                            "I": np.linspace(90, 99, 30), "J": np.linspace(60, 66, 30),
                            "K": np.linspace(70, 77, 30)}, index=idx)
    target = forward_excess_return(prices, horizon=5, min_universe_size=10)
    finite = target.dropna(how="all")
    # Every valid target should be ~0
    assert (finite.abs().to_numpy() < 1e-12).sum() == finite.size


def test_target_cross_sectional_mean_is_zero():
    """Per-date mean of target across active members is 0 by construction."""
    prices = _prices(100, [f"T{i}" for i in range(20)])
    target = forward_excess_return(prices, horizon=5, min_universe_size=10)
    per_date_mean = target.mean(axis=1, skipna=True).dropna()
    np.testing.assert_allclose(per_date_mean.to_numpy(), 0.0, atol=1e-12)


def test_min_universe_size_filters_thin_dates():
    """When fewer than min_universe_size members have data on t+h, all targets
    on t are NaN."""
    prices = _prices(50, ["A", "B", "C"])
    target = forward_excess_return(prices, horizon=5, min_universe_size=10)
    assert target.isna().all().all()


def test_target_horizon_bounds():
    prices = _prices(30, ["A", "B", "C"])
    with pytest.raises(ValueError, match="horizon"):
        forward_excess_return(prices, horizon=0, min_universe_size=1)


def test_target_uses_pit_membership_when_provided():
    """Non-member tickers on a date get NaN target even if they have prices."""
    prices = _prices(50, [f"T{i}" for i in range(15)])
    # A membership matrix that only lets in the first 12 names
    members = pd.DataFrame(False, index=prices.index, columns=prices.columns)
    members[[f"T{i}" for i in range(12)]] = True

    target = forward_excess_return(prices, horizon=5, pit_membership=members, min_universe_size=10)
    # T12, T13, T14 must all be NaN
    for excluded in ["T12", "T13", "T14"]:
        assert target[excluded].isna().all()
    # T0..T11 have valid targets on most dates
    assert target["T0"].notna().sum() > 20


def test_target_forward_lookback_MUST_FAIL():
    """assert_feature_lookback SHOULD reject the target function — it is
    forward-looking by definition. This is a positive test for the audit
    tool itself."""
    prices = _prices(120, [f"T{i}" for i in range(12)])
    with pytest.raises(AssertionError):
        assert_feature_lookback(
            lambda df: forward_excess_return(df, 5, min_universe_size=1)
                .stack(future_stack=True),
            prices,
        )


# ---- build_targets (multi-horizon) --------------------------------------


def test_build_targets_produces_one_column_per_horizon():
    prices = _prices(150, [f"T{i}" for i in range(15)])
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    targets = build_targets(prices, horizons=[1, 5, 10], pit_membership=members, min_universe_size=1)
    assert set(targets.columns) == {"target_h1", "target_h5", "target_h10"}
    assert list(targets.index.names) == ["date", "ticker"]


def test_build_targets_default_horizons():
    prices = _prices(300, [f"T{i}" for i in range(15)])
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    targets = build_targets(prices, pit_membership=members, min_universe_size=1)
    assert set(targets.columns) == {f"target_h{h}" for h in DEFAULT_HORIZONS}


# ---- pit_membership_matrix ---------------------------------------------


def test_pit_membership_matrix_reflects_csv():
    """Uses the real configs/universe.csv snapshot."""
    dates = pd.bdate_range("2020-01-02", "2020-12-31", name="date")
    tickers = ["AAPL", "TSLA", "ETSY", "META"]
    m = pit_membership_matrix(dates, tickers)
    # AAPL is a member throughout the year
    assert m["AAPL"].all()
    # TSLA joined 2020-12-21 → only late-December is True
    assert not m["TSLA"].iloc[0]
    assert m["TSLA"].loc[pd.Timestamp("2020-12-21"):].all()
    # ETSY joined 2020-09-21 → False before, True from that date on
    assert not m["ETSY"].loc[:pd.Timestamp("2020-09-18")].any()
    assert m["ETSY"].loc[pd.Timestamp("2020-09-21"):].all()


# ---- Cache -------------------------------------------------------------


def test_target_spec_hash_is_stable():
    assert target_spec_hash([1, 5, 10]) == target_spec_hash([10, 5, 1])  # sorted
    assert target_spec_hash([1, 5, 10]) != target_spec_hash([1, 5, 11])


def test_cache_path_reflects_hash(tmp_path, monkeypatch):
    from src.features import targets as tgt_mod
    monkeypatch.setattr(tgt_mod, "TARGETS_DIR", tmp_path)
    p1 = cached_targets_path([1, 5])
    p2 = cached_targets_path([1, 5])
    p3 = cached_targets_path([1, 5, 10])
    assert p1 == p2 and p1 != p3


# ---- Real-data acceptance ----------------------------------------------


def test_real_universe_h20_has_over_1m_rows():
    from datetime import date
    from src.benchmarks.suite import long_to_wide_close
    from src.data.ohlcv import OHLCV_DIR, get_ohlcv
    from src.universe.pit import universe_union

    if not OHLCV_DIR.exists() or len(list(OHLCV_DIR.glob("*.parquet"))) < 100:
        pytest.skip("OHLCV cache not warmed for the full universe")

    tickers = universe_union(date(2015, 1, 1), date.today())
    long_df = get_ohlcv(tickers, date(2015, 1, 1), date.today())
    if long_df.empty:
        pytest.skip("no OHLCV data")

    prices = long_to_wide_close(long_df)
    targets = build_targets(prices, horizons=[20], min_universe_size=10)
    n = int(targets["target_h20"].notna().sum())
    assert n > 1_000_000, f"expected >1M h=20 targets, got {n:,}"

    # Cross-sectional mean must be ≈ 0 per date (by construction)
    wide = targets["target_h20"].unstack("ticker")
    per_date_mean = wide.mean(axis=1, skipna=True).dropna()
    assert per_date_mean.abs().max() < 1e-10, (
        f"per-date mean of target should be zero; max was {per_date_mean.abs().max()}"
    )
