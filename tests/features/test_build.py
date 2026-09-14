import numpy as np
import pandas as pd
import pytest

from src.features.build import (
    RAW_FEATURE_SPEC,
    build_feature_matrix,
    cached_path,
    compute_raw_features,
    feature_spec_hash,
    load_or_build_feature_matrix,
)


def _synth(n: int, tickers: list[str], seed: int = 0):
    idx = pd.bdate_range("2020-01-02", periods=n, name="date")
    rng = np.random.default_rng(seed)
    prices = pd.DataFrame(
        {t: np.cumprod([100.0] + list(1 + rng.normal(0.0005, 0.02, size=n - 1))) for t in tickers},
        index=idx,
    )
    volume = pd.DataFrame(
        {t: rng.lognormal(15, 0.5, size=n) for t in tickers},
        index=idx,
    )
    market_rng = np.random.default_rng(seed + 1000)
    market_prices = pd.Series(
        np.cumprod([100.0] + list(1 + market_rng.normal(0.0005, 0.01, size=n - 1))),
        index=idx, name="SPY",
    )
    return prices, volume, market_prices


def _d_map(tickers: list[str], value: float = 0.4) -> dict[str, float]:
    return {t: value for t in tickers}


def _sector_map(tickers: list[str]) -> dict[str, str]:
    sectors = ["Alpha", "Beta", "Gamma"]
    return {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}


def test_feature_spec_hash_is_stable():
    h1 = feature_spec_hash()
    h2 = feature_spec_hash()
    assert h1 == h2
    assert len(h1) == 8


def test_feature_spec_hash_differs_with_transform_flags():
    h_xs_only = feature_spec_hash(include_cross_section=True, include_sector_neutral=False)
    h_both = feature_spec_hash(include_cross_section=True, include_sector_neutral=True,
                                sector_map={"A": "X"})
    assert h_xs_only != h_both


def test_feature_spec_hash_differs_with_d_map():
    h_no_d = feature_spec_hash(d_per_ticker=None)
    h_with_d = feature_spec_hash(d_per_ticker={"A": 0.5})
    assert h_no_d != h_with_d


def test_compute_raw_features_needs_market_for_beta():
    prices, volume, _ = _synth(150, ["A", "B", "C"])
    with pytest.raises(ValueError, match="market_prices"):
        compute_raw_features(prices, volume)


def test_compute_raw_features_needs_d_map_for_frac_diff():
    prices, volume, market = _synth(150, ["A", "B", "C"])
    with pytest.raises(ValueError, match="d_per_ticker"):
        compute_raw_features(prices, volume, market_prices=market)


def test_compute_raw_features_produces_one_frame_per_spec():
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])
    raw = compute_raw_features(prices, volume, market_prices=market, d_per_ticker=d_map)
    assert set(raw.keys()) == {s["name"] for s in RAW_FEATURE_SPEC}
    for name, frame in raw.items():
        assert frame.shape == prices.shape, f"{name} has wrong shape"


def test_build_matrix_default_columns():
    """Without sector_neutral: 3 transforms per raw (raw + xs_rank + xs_zscore)."""
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])
    mat = build_feature_matrix(
        prices, volume,
        market_prices=market, d_per_ticker=d_map,
    )
    n_raw = len(RAW_FEATURE_SPEC)
    assert mat.shape[1] == 3 * n_raw
    assert set(mat.columns) >= {"momentum_12_1", "rolling_beta_60", "idio_vol_60",
                                 "frac_diff_log_price_calibrated"}


def test_build_matrix_with_sector_neutral():
    """With sector_neutral: 5 transforms per raw."""
    prices, volume, market = _synth(300, ["A", "B", "C", "D", "E", "F"])
    d_map = _d_map(["A", "B", "C", "D", "E", "F"])
    sector_map = _sector_map(["A", "B", "C", "D", "E", "F"])
    mat = build_feature_matrix(
        prices, volume,
        market_prices=market, d_per_ticker=d_map,
        sector_map=sector_map, include_sector_neutral=True,
    )
    n_raw = len(RAW_FEATURE_SPEC)
    assert mat.shape[1] == 5 * n_raw
    for name in ["momentum_12_1", "sector_rank_momentum_12_1", "sector_zscore_momentum_12_1"]:
        assert name in mat.columns


def test_build_matrix_without_xs():
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])
    mat = build_feature_matrix(
        prices, volume,
        market_prices=market, d_per_ticker=d_map,
        include_cross_section=False,
    )
    assert mat.shape[1] == len(RAW_FEATURE_SPEC)


def test_build_matrix_sector_neutral_without_map_raises():
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])
    with pytest.raises(ValueError, match="sector_map"):
        build_feature_matrix(
            prices, volume,
            market_prices=market, d_per_ticker=d_map,
            include_sector_neutral=True,
        )


def test_xs_rank_row_mean_around_half():
    prices, volume, market = _synth(300, [f"T{i}" for i in range(20)])
    d_map = _d_map([f"T{i}" for i in range(20)])
    mat = build_feature_matrix(prices, volume, market_prices=market, d_per_ticker=d_map).dropna()
    a_date = mat.index.get_level_values("date").unique()[10]
    slice_ = mat.xs(a_date, level=0)["xs_rank_log_return_1"]
    assert 0.4 < slice_.mean() < 0.6


def test_xs_zscore_row_mean_around_zero():
    prices, volume, market = _synth(300, [f"T{i}" for i in range(20)])
    d_map = _d_map([f"T{i}" for i in range(20)])
    mat = build_feature_matrix(prices, volume, market_prices=market, d_per_ticker=d_map).dropna()
    a_date = mat.index.get_level_values("date").unique()[10]
    slice_ = mat.xs(a_date, level=0)["xs_zscore_log_return_1"]
    assert abs(slice_.mean()) < 1e-9


def test_load_or_build_uses_cache(tmp_path, monkeypatch):
    from src.features import build as build_mod
    monkeypatch.setattr(build_mod, "FEATURES_DIR", tmp_path)
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])

    m1 = load_or_build_feature_matrix(prices, volume, market_prices=market, d_per_ticker=d_map)
    assert cached_path(d_per_ticker=d_map).parent == tmp_path
    assert cached_path(d_per_ticker=d_map).exists()

    prices2 = prices.copy()
    prices2.iloc[-10:] += 5.0  # different data
    m2 = load_or_build_feature_matrix(prices2, volume, market_prices=market, d_per_ticker=d_map)  # cache HIT
    pd.testing.assert_frame_equal(m1, m2)


def test_load_or_build_force_rebuild(tmp_path, monkeypatch):
    from src.features import build as build_mod
    monkeypatch.setattr(build_mod, "FEATURES_DIR", tmp_path)
    prices, volume, market = _synth(300, ["A", "B", "C"])
    d_map = _d_map(["A", "B", "C"])

    m1 = load_or_build_feature_matrix(prices, volume, market_prices=market, d_per_ticker=d_map)
    prices2 = prices.copy()
    prices2.iloc[-30:] += 5.0
    m2 = load_or_build_feature_matrix(
        prices2, volume, market_prices=market, d_per_ticker=d_map, force_rebuild=True,
    )
    assert not m1.equals(m2)


def test_hash_invalidates_on_sector_map_change():
    """Changing sector_map should produce a different cache path."""
    d_map = _d_map(["A", "B"])
    p1 = cached_path(include_sector_neutral=True, sector_map={"A": "X", "B": "Y"}, d_per_ticker=d_map)
    p2 = cached_path(include_sector_neutral=True, sector_map={"A": "Y", "B": "X"}, d_per_ticker=d_map)
    assert p1 != p2


def test_hash_invalidates_on_d_map_change():
    p1 = cached_path(d_per_ticker={"A": 0.4})
    p2 = cached_path(d_per_ticker={"A": 0.5})
    assert p1 != p2


# ---- Real-data acceptance -----------------------------------------------


def test_real_universe_produces_meaningful_matrix():
    """Full real universe over 2015-today with Phase 3 features."""
    from datetime import date
    import json

    from src.benchmarks.suite import long_to_wide_close
    from src.data.ohlcv import OHLCV_DIR, get_ohlcv
    from src.settings import CONFIGS_DIR
    from src.universe.pit import universe_union
    from src.universe.sectors import load_sector_map

    if not OHLCV_DIR.exists() or len(list(OHLCV_DIR.glob("*.parquet"))) < 100:
        pytest.skip("OHLCV cache not warmed for the full universe")
    if not (CONFIGS_DIR / "frac_diff_d.json").exists():
        pytest.skip("frac_diff_d.json not present — run scripts/calibrate_frac_diff_d.py")

    tickers = universe_union(date(2015, 1, 1), date.today())
    long_df = get_ohlcv(tickers, date(2015, 1, 1), date.today())
    if long_df.empty:
        pytest.skip("no OHLCV data")

    prices = long_to_wide_close(long_df)
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()
    spy_df = get_ohlcv(["SPY"], date(2015, 1, 1), date.today())
    market_prices = spy_df.pivot(index="date", columns="ticker", values="close")["SPY"]

    d_map = json.loads((CONFIGS_DIR / "frac_diff_d.json").read_text())["d_per_ticker"]
    sector_map = load_sector_map()

    mat = build_feature_matrix(
        prices, volume,
        market_prices=market_prices,
        sector_map=sector_map,
        d_per_ticker=d_map,
        include_sector_neutral=True,
    )
    finite = mat.dropna(how="all")
    n_raw = len(RAW_FEATURE_SPEC)
    assert mat.shape[1] == 5 * n_raw
    assert len(finite) > 1_000_000
