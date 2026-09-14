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
    return prices, volume


def test_feature_spec_hash_is_stable():
    h1 = feature_spec_hash()
    h2 = feature_spec_hash()
    assert h1 == h2
    assert len(h1) == 8


def test_compute_raw_features_produces_one_frame_per_spec():
    prices, volume = _synth(150, ["A", "B", "C"])
    raw = compute_raw_features(prices, volume)
    assert set(raw.keys()) == {s["name"] for s in RAW_FEATURE_SPEC}
    for name, frame in raw.items():
        assert frame.shape == prices.shape, f"{name} has wrong shape"


def test_build_matrix_columns_and_index():
    prices, volume = _synth(300, ["A", "B", "C"])
    mat = build_feature_matrix(prices, volume)
    # N raw + N xs_rank + N xs_zscore
    n_raw = len(RAW_FEATURE_SPEC)
    assert mat.shape[1] == 3 * n_raw
    assert set(mat.columns) >= {"log_return_1", "xs_rank_log_return_1", "xs_zscore_log_return_1"}
    assert {"dist_52w_high", "return_skew_60", "return_kurt_60", "amihud_illiq_20"} <= set(mat.columns)
    assert list(mat.index.names) == ["date", "ticker"]


def test_build_matrix_without_xs():
    prices, volume = _synth(100, ["A", "B"])
    mat = build_feature_matrix(prices, volume, include_cross_section=False)
    assert mat.shape[1] == len(RAW_FEATURE_SPEC)  # 9


def test_xs_rank_row_mean_around_half():
    # 300 days to clear the 252-day dist_52w_high warmup
    prices, volume = _synth(300, [f"T{i}" for i in range(20)])
    mat = build_feature_matrix(prices, volume).dropna()
    a_date = mat.index.get_level_values("date").unique()[10]
    slice_ = mat.xs(a_date, level=0)["xs_rank_log_return_1"]
    assert 0.4 < slice_.mean() < 0.6


def test_xs_zscore_row_mean_around_zero():
    prices, volume = _synth(300, [f"T{i}" for i in range(20)])
    mat = build_feature_matrix(prices, volume).dropna()
    a_date = mat.index.get_level_values("date").unique()[10]
    slice_ = mat.xs(a_date, level=0)["xs_zscore_log_return_1"]
    assert abs(slice_.mean()) < 1e-9


def test_load_or_build_uses_cache(tmp_path, monkeypatch):
    from src.features import build as build_mod

    monkeypatch.setattr(build_mod, "FEATURES_DIR", tmp_path)
    prices, volume = _synth(150, ["A", "B", "C"])

    m1 = load_or_build_feature_matrix(prices, volume)
    assert cached_path().parent == tmp_path
    assert cached_path().exists()

    # Second call reads from cache — modify prices to prove that
    prices2 = prices * 999
    m2 = load_or_build_feature_matrix(prices2, volume)  # cache HIT
    pd.testing.assert_frame_equal(m1, m2)


def test_load_or_build_force_rebuild_bypasses_cache(tmp_path, monkeypatch):
    from src.features import build as build_mod

    monkeypatch.setattr(build_mod, "FEATURES_DIR", tmp_path)
    prices, volume = _synth(150, ["A", "B", "C"])

    m1 = load_or_build_feature_matrix(prices, volume)
    # Uniform scaling doesn't change log returns / vol / bollinger / RSI, so we
    # add a small non-multiplicative shock instead to force features to differ.
    prices2 = prices.copy()
    prices2.iloc[-30:] += 5.0
    m2 = load_or_build_feature_matrix(prices2, volume, force_rebuild=True)
    assert not m1.equals(m2)


# ---- Real-data acceptance -----------------------------------------------


def test_real_universe_produces_1m_rows():
    """Acceptance: full real universe over 2015-today produces >1M rows."""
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
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()

    mat = build_feature_matrix(prices, volume)
    # Drop rows where all features are NaN (fully warmup rows)
    finite = mat.dropna(how="all")
    assert len(finite) > 1_000_000, f"expected >1M rows, got {len(finite)}"
