import numpy as np
import pandas as pd
import pytest

from src.metrics.bootstrap import (
    BootstrapResult,
    block_bootstrap_ic,
    block_bootstrap_scalar,
    block_bootstrap_sharpe,
)


def test_bootstrap_scalar_reproduces_mean():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    r = block_bootstrap_scalar(x, np.mean, n_iters=1000, block_len=1)
    # Bootstrap mean of the sample mean is ≈ the sample mean
    assert abs(r.mean - x.mean()) < 0.1


def test_bootstrap_ci_covers_true_value_for_gaussian_mean():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    r = block_bootstrap_scalar(x, np.mean, n_iters=2000, block_len=1)
    # True population mean is 0; bootstrap 95% CI should contain 0
    assert r.ci_low < 0 < r.ci_high


def test_bootstrap_sharpe_se_matches_analytic_for_gaussian_returns():
    """For iid daily returns with SR=0, analytic annualised Sharpe SE is
    sqrt(252 / n)."""
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0, 0.01, size=2520))
    r = block_bootstrap_sharpe(returns, n_iters=2000, block_len=1)
    analytic_se = np.sqrt(252 / 2520)   # ≈ 0.316
    assert abs(r.se - analytic_se) < 0.1


def test_bootstrap_sharpe_positive_signal_ci_excludes_zero():
    """Returns with strong positive Sharpe: 95% CI should not contain 0."""
    rng = np.random.default_rng(0)
    # Daily mean 0.005, std 0.01 → daily SR = 0.5, annualised ≈ 7.9
    returns = pd.Series(rng.normal(0.005, 0.01, size=1000))
    r = block_bootstrap_sharpe(returns, n_iters=2000, block_len=5)
    assert r.ci_low > 0


def test_bootstrap_rejects_bad_block_len():
    x = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="block_len"):
        block_bootstrap_scalar(x, np.mean, n_iters=100, block_len=20)


def test_bootstrap_rejects_short_series():
    with pytest.raises(ValueError, match="too short"):
        block_bootstrap_scalar(np.array([1.0]), np.mean, n_iters=100, block_len=1)


# ---- IC bootstrap --------------------------------------------------------


def test_bootstrap_ic_on_perfect_predictor():
    """Perfect predictor per date → IC = 1 → bootstrap CI tightly around 1."""
    dates = pd.date_range("2024-01-01", periods=50)
    tickers = list("ABCDEFGHIJ")
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    y = pd.Series(rng.standard_normal(len(idx)), index=idx, name="y")
    preds = y.copy()

    r = block_bootstrap_ic(preds, y, n_iters=500, block_len=5)
    assert r.mean == pytest.approx(1.0)
    assert r.ci_low > 0.95


def test_bootstrap_ic_on_independent_preds_ci_contains_zero():
    dates = pd.date_range("2024-01-01", periods=100)
    tickers = [f"T{i}" for i in range(20)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    preds = pd.Series(rng.standard_normal(len(idx)), index=idx)
    targets = pd.Series(rng.standard_normal(len(idx)), index=idx)

    r = block_bootstrap_ic(preds, targets, n_iters=1000, block_len=5)
    assert r.ci_low < 0 < r.ci_high
