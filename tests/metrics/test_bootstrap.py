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


# ---- Delta bootstraps ---------------------------------------------------


def test_delta_sharpe_identical_series_ci_tight_around_zero():
    """Paired delta bootstrap on two identical series → mean ≈ 0, CI tight."""
    from src.metrics.bootstrap import block_bootstrap_delta_sharpe
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.001, 0.02, size=500))
    r = block_bootstrap_delta_sharpe(returns, returns, n_iters=1000, block_len=5)
    assert abs(r.mean) < 1e-9
    assert r.ci_high - r.ci_low < 0.01


def test_delta_sharpe_a_dominates_b_ci_excludes_zero():
    """When series A has a real edge over B, the paired CI excludes zero."""
    from src.metrics.bootstrap import block_bootstrap_delta_sharpe
    rng = np.random.default_rng(0)
    n = 1500
    common_noise = rng.normal(0, 0.01, size=n)
    a = pd.Series(0.001 + common_noise + rng.normal(0, 0.005, size=n))   # positive drift
    b = pd.Series(0.0000 + common_noise + rng.normal(0, 0.005, size=n))  # zero drift
    r = block_bootstrap_delta_sharpe(a, b, n_iters=1000, block_len=5)
    assert r.ci_low > 0, f"CI [{r.ci_low}, {r.ci_high}] should exclude zero"


def test_delta_scalar_shape_mismatch_raises():
    from src.metrics.bootstrap import block_bootstrap_delta_scalar
    import numpy as np
    with pytest.raises(ValueError, match="shape"):
        block_bootstrap_delta_scalar(
            np.arange(10, dtype=float),
            np.arange(20, dtype=float),
            np.mean,
            n_iters=100,
            block_len=1,
        )


def test_delta_ic_paired_bootstrap():
    """Two IC series where model_a has higher aggregate IC → paired CI positive."""
    from src.metrics.bootstrap import block_bootstrap_delta_ic
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=200)
    tickers = [f"T{i}" for i in range(20)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    targets = pd.Series(rng.standard_normal(len(idx)), index=idx)
    # model_a is 0.3-correlated with targets, model_b is 0.05-correlated
    preds_a = pd.Series(0.3 * targets + 0.95 * pd.Series(rng.standard_normal(len(idx)), index=idx), index=idx)
    preds_b = pd.Series(0.05 * targets + 0.99 * pd.Series(rng.standard_normal(len(idx)), index=idx), index=idx)
    r = block_bootstrap_delta_ic(preds_a, preds_b, targets, n_iters=500, block_len=5)
    assert r.mean > 0
    assert r.ci_low > 0, f"Delta-IC CI [{r.ci_low}, {r.ci_high}] should exclude zero"
