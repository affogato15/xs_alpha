import numpy as np
import pandas as pd
import pytest

from src.metrics.placebo import PlaceboResult, placebo_strategy_test
from src.models.ridge import train_ridge


def _dataset(n_dates=100, n_tickers=20, planted_signal_strength: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_dates, name="date")
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    n = len(idx)
    X = pd.DataFrame(
        {"f0": rng.standard_normal(n), "f1": rng.standard_normal(n), "f2": rng.standard_normal(n)},
        index=idx,
    )
    if planted_signal_strength == 0:
        y = pd.Series(rng.standard_normal(n), index=idx)
    else:
        y = planted_signal_strength * X["f0"] + rng.standard_normal(n) * 0.5
    return X, y


def test_placebo_null_dataset_gives_middle_percentile():
    """When target is pure noise, real IC ≈ 0 sits inside the placebo
    distribution (percentile in the 20-80 range)."""
    X, y = _dataset(n_dates=80, planted_signal_strength=0.0)
    X_train, X_val = X.loc[:X.index.get_level_values("date").unique()[50]], \
                     X.loc[X.index.get_level_values("date").unique()[50]:]
    y_train, y_val = y.loc[X_train.index], y.loc[X_val.index]

    result = placebo_strategy_test(
        train_fn=lambda X, y: train_ridge(X, y),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_iters=50,
    )
    assert 0.1 < result.percentile < 0.9, (
        f"pure-noise setup should sit in the middle of the placebo dist; "
        f"percentile={result.percentile:.2f}"
    )


def test_placebo_planted_signal_gives_high_percentile():
    """With a strong planted signal, real IC lands at or near the top of
    the placebo distribution."""
    X, y = _dataset(n_dates=100, planted_signal_strength=2.0)
    dates = X.index.get_level_values("date").unique()
    cut = dates[60]
    X_train = X.loc[X.index.get_level_values("date") <= cut]
    X_val = X.loc[X.index.get_level_values("date") > cut]
    y_train, y_val = y.loc[X_train.index], y.loc[X_val.index]

    result = placebo_strategy_test(
        train_fn=lambda X, y: train_ridge(X, y),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_iters=50,
    )
    assert result.percentile > 0.9, (
        f"strong-signal setup should beat the placebo dist; "
        f"percentile={result.percentile:.2f}, real={result.real:.4f}"
    )


def test_placebo_returns_expected_shape():
    X, y = _dataset(50, 15)
    X_train, X_val = X.iloc[:400], X.iloc[400:]
    y_train, y_val = y.iloc[:400], y.iloc[400:]
    result = placebo_strategy_test(
        train_fn=lambda X, y: train_ridge(X, y),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_iters=20,
    )
    assert isinstance(result, PlaceboResult)
    assert result.distribution.shape == (20,)
    assert 0 <= result.percentile <= 1
    assert result.p_value == pytest.approx(1.0 - result.percentile)
