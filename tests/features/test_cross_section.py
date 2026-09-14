import numpy as np
import pandas as pd
import pytest

from src.features.cross_section import cross_sectional_rank, cross_sectional_zscore


def test_rank_percentile_scaling():
    """With 5 tickers per row and all distinct values, ranks are 0.2, 0.4, ..., 1.0."""
    df = pd.DataFrame(
        [[1, 2, 3, 4, 5]],
        columns=list("ABCDE"),
        index=pd.date_range("2024-01-01", periods=1),
    )
    r = cross_sectional_rank(df)
    np.testing.assert_allclose(sorted(r.iloc[0].to_numpy()), [0.2, 0.4, 0.6, 0.8, 1.0])


def test_rank_row_mean_is_half():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.standard_normal((10, 20)),
        index=pd.bdate_range("2024-01-02", periods=10),
    )
    r = cross_sectional_rank(df)
    row_means = r.mean(axis=1)
    # With no NaN and >2 columns, per-row rank mean equals mean of {1/n, ..., n/n}
    # = (n+1)/(2n). For n=20 → 21/40 = 0.525.
    n = df.shape[1]
    expected = (n + 1) / (2 * n)
    np.testing.assert_allclose(row_means.to_numpy(), expected, atol=1e-9)


def test_rank_handles_nan():
    df = pd.DataFrame(
        [[1.0, float("nan"), 3.0, 4.0, 5.0]],
        columns=list("ABCDE"),
        index=pd.date_range("2024-01-01", periods=1),
    )
    r = cross_sectional_rank(df)
    assert pd.isna(r.iloc[0]["B"])
    # Other four ranked: 0.25, 0.5, 0.75, 1.0
    np.testing.assert_allclose(
        sorted(r.iloc[0].dropna().to_numpy()), [0.25, 0.5, 0.75, 1.0]
    )


def test_zscore_row_mean_is_zero():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.standard_normal((10, 20)),
        index=pd.bdate_range("2024-01-02", periods=10),
    )
    z = cross_sectional_zscore(df)
    row_means = z.mean(axis=1)
    np.testing.assert_allclose(row_means.to_numpy(), 0.0, atol=1e-12)


def test_zscore_row_std_is_one():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.standard_normal((10, 20)),
        index=pd.bdate_range("2024-01-02", periods=10),
    )
    z = cross_sectional_zscore(df)
    row_stds = z.std(axis=1, ddof=1)
    np.testing.assert_allclose(row_stds.to_numpy(), 1.0, atol=1e-12)


def test_zscore_handles_nan():
    df = pd.DataFrame(
        [[1.0, float("nan"), 3.0]],
        index=pd.date_range("2024-01-01", periods=1),
    )
    z = cross_sectional_zscore(df)
    assert pd.isna(z.iloc[0, 1])
    # Two non-NaN values symmetrical → z-scores are ±1/sqrt(2) or similar
    finite_vals = z.iloc[0].dropna().to_numpy()
    assert np.abs(finite_vals.mean()) < 1e-12
