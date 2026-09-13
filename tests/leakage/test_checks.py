import numpy as np
import pandas as pd
import pytest

from src.leakage import (
    NOISE_COLUMN,
    add_noise_feature,
    assert_feature_lookback,
    assert_noise_not_important,
    shuffle_target,
)


# ---- add_noise_feature ---------------------------------------------------


def test_add_noise_feature_appends_column():
    X = pd.DataFrame({"a": [1, 2, 3, 4]})
    out = add_noise_feature(X, seed=0)
    assert NOISE_COLUMN in out.columns
    assert list(out.columns) == ["a", NOISE_COLUMN]
    assert len(out) == len(X)
    # Original is not mutated
    assert NOISE_COLUMN not in X.columns


def test_add_noise_feature_is_seed_deterministic():
    X = pd.DataFrame({"a": np.arange(50)})
    a = add_noise_feature(X, seed=42)
    b = add_noise_feature(X, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_add_noise_feature_rejects_existing_name():
    X = pd.DataFrame({NOISE_COLUMN: [0, 1]})
    with pytest.raises(ValueError, match="already present"):
        add_noise_feature(X)


# ---- assert_noise_not_important -----------------------------------------


def test_assert_noise_not_important_passes_when_ranked_low():
    importances = pd.Series({"good_1": 0.8, "good_2": 0.5, NOISE_COLUMN: 0.01, "good_3": 0.3})
    assert_noise_not_important(importances, top_k=2)  # noise not in top 2


def test_assert_noise_not_important_fails_when_ranked_high():
    importances = pd.Series({NOISE_COLUMN: 0.9, "good_1": 0.5, "good_2": 0.3})
    with pytest.raises(AssertionError, match="ranked #1"):
        assert_noise_not_important(importances, top_k=2)


def test_assert_noise_not_important_uses_absolute_value():
    """Signed importances are compared by magnitude."""
    importances = pd.Series({NOISE_COLUMN: -0.9, "good_1": 0.5, "good_2": 0.3})
    with pytest.raises(AssertionError):
        assert_noise_not_important(importances, top_k=2)


def test_assert_noise_not_important_requires_noise_present():
    importances = pd.Series({"a": 0.5, "b": 0.3})
    with pytest.raises(ValueError, match="not in importances"):
        assert_noise_not_important(importances)


# ---- shuffle_target ------------------------------------------------------


def test_shuffle_target_preserves_values_and_index():
    y = pd.Series(np.arange(50, dtype=float), name="target")
    shuffled = shuffle_target(y, seed=0)
    assert shuffled.name == y.name
    assert list(shuffled.index) == list(y.index)
    np.testing.assert_array_equal(sorted(shuffled), sorted(y))


def test_shuffle_target_actually_shuffles():
    y = pd.Series(np.arange(50, dtype=float))
    shuffled = shuffle_target(y, seed=0)
    assert not shuffled.equals(y), "shuffle produced identical order"


def test_shuffle_target_seed_determinism():
    y = pd.Series(np.arange(50, dtype=float))
    a = shuffle_target(y, seed=1)
    b = shuffle_target(y, seed=1)
    pd.testing.assert_series_equal(a, b)


def test_shuffle_target_within_date_permutes_within_group():
    dates = pd.date_range("2024-01-01", periods=3)
    tickers = ["A", "B", "C", "D"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    y = pd.Series(np.arange(12, dtype=float), index=idx)

    shuffled = shuffle_target(y, seed=0, within_date=True)

    # Same per-date multiset, different order.
    for d in dates:
        assert sorted(shuffled.xs(d, level=0)) == sorted(y.xs(d, level=0))
    # And global multiset preserved.
    np.testing.assert_array_equal(sorted(shuffled), sorted(y))


def test_shuffle_target_within_date_requires_multiindex():
    y = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="MultiIndex"):
        shuffle_target(y, within_date=True)


def test_shuffle_target_destroys_correlation_with_features():
    """Realistic sanity: after shuffling, any feature loses its correlation
    with the target."""
    rng = np.random.default_rng(0)
    n = 500
    feature = rng.standard_normal(n)
    target = feature * 0.8 + rng.standard_normal(n) * 0.1

    y = pd.Series(target)
    x = pd.Series(feature)

    corr_before = x.corr(y)
    corr_after = x.corr(shuffle_target(y, seed=0))
    assert corr_before > 0.9
    assert abs(corr_after) < 0.15


# ---- assert_feature_lookback --------------------------------------------


def _daily(n: int) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n, name="date")
    return pd.DataFrame({"close": np.arange(n, dtype=float) + 100}, index=idx)


def test_lookback_passes_on_causal_feature():
    """5-day rolling mean uses only past data."""
    def past_5d_mean(df: pd.DataFrame) -> pd.Series:
        return df["close"].rolling(5).mean()

    assert_feature_lookback(past_5d_mean, _daily(60))


def test_lookback_fails_on_forward_shift():
    """Shift(-1) uses tomorrow's close."""
    def leaky(df: pd.DataFrame) -> pd.Series:
        return df["close"].shift(-1)

    with pytest.raises(AssertionError, match="future data"):
        assert_feature_lookback(leaky, _daily(60))


def test_lookback_fails_on_reverse_rolling():
    """Reversed cumulative max reads from the future."""
    def leaky(df: pd.DataFrame) -> pd.Series:
        return df["close"].iloc[::-1].cummax().iloc[::-1]

    with pytest.raises(AssertionError):
        assert_feature_lookback(leaky, _daily(60))


def test_lookback_passes_on_multiindex_feature():
    """Cross-sectional feature returning a (date, ticker) Series."""
    idx_dates = pd.bdate_range("2024-01-02", periods=40, name="date")
    idx = pd.MultiIndex.from_product([idx_dates, ["A", "B"]], names=["date", "ticker"])
    long_df = pd.DataFrame(
        {"close": np.arange(len(idx), dtype=float) + 100},
        index=idx,
    )

    def past_return(df: pd.DataFrame) -> pd.Series:
        """Past 1-day return per ticker, causal."""
        wide = df["close"].unstack("ticker").sort_index()
        r = wide.pct_change(fill_method=None)
        return r.stack(future_stack=True).reorder_levels(["date", "ticker"]).sort_index()

    assert_feature_lookback(past_return, long_df)


def test_lookback_rejects_non_series_return():
    def bad(df: pd.DataFrame) -> pd.DataFrame:
        return df

    with pytest.raises(TypeError, match="pd.Series"):
        assert_feature_lookback(bad, _daily(30))


# ---- End-to-end demo: correlation-as-importance -------------------------


def test_pipeline_catches_leaked_target_via_importance():
    """A pipeline that mistakenly includes the target as a feature — the
    'importance' (|correlation|) puts it above noise, and above legitimate
    features. This confirms the tripwire is wired correctly."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "real_signal": rng.standard_normal(n) * 0.5,
            "junk_1": rng.standard_normal(n),
            "junk_2": rng.standard_normal(n),
        }
    )
    y = df["real_signal"] * 0.6 + rng.standard_normal(n) * 0.1

    df = add_noise_feature(df, seed=1)
    df["__leaked_target__"] = y  # bug: target is in features

    importances = df.corrwith(y).abs()

    # Sanity check: leaked target is #1, noise is not in top-2
    ranked = importances.sort_values(ascending=False)
    assert ranked.index[0] == "__leaked_target__"
    assert NOISE_COLUMN not in ranked.head(2).index

    # The noise tripwire still passes (noise itself is low),
    # but the leak surfaces via the leaked column dominating.
    assert_noise_not_important(importances, top_k=2)
