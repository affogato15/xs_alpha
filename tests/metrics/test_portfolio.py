import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.metrics.portfolio import (
    _EULER_GAMMA,
    calmar,
    deflated_sharpe,
    max_drawdown,
    sharpe,
    sortino,
    time_to_recovery,
)


# ---- sharpe -------------------------------------------------------------


def test_sharpe_matches_manual_formula():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.01])
    excess = r - 0.0
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(252)
    assert sharpe(r) == pytest.approx(expected)


def test_sharpe_alternating_zero_mean_is_zero():
    r = pd.Series([0.01, -0.01] * 50)
    assert sharpe(r) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_negative_returns_negative_sr():
    r = pd.Series([-0.01, -0.02, -0.005, -0.015])
    assert sharpe(r) < 0


def test_sharpe_requires_at_least_two():
    with pytest.raises(ValueError):
        sharpe(pd.Series([0.01]))


# ---- sortino ------------------------------------------------------------


def test_sortino_matches_manual_formula():
    r = pd.Series([0.02, -0.03, 0.01, -0.02, 0.03])
    excess = r.to_numpy()
    dstd = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    expected = excess.mean() / dstd * np.sqrt(252)
    assert sortino(r) == pytest.approx(expected)


def test_sortino_all_positive_is_inf():
    r = pd.Series([0.01, 0.02, 0.03])
    assert sortino(r) == float("inf")


# ---- max_drawdown ------------------------------------------------------


def test_max_drawdown_single_negative():
    """returns=[-0.5] → eq=[1.0, 0.5] → DD = 0.5."""
    assert max_drawdown(pd.Series([-0.5])) == pytest.approx(0.5)


def test_max_drawdown_peak_then_trough():
    """returns=[0.1, -0.5]. eq=[1.0, 1.1, 0.55]. DD = (1.1 - 0.55) / 1.1 = 0.5."""
    assert max_drawdown(pd.Series([0.1, -0.5])) == pytest.approx(0.5)


def test_max_drawdown_no_drawdown():
    assert max_drawdown(pd.Series([0.01, 0.02, 0.005])) == pytest.approx(0.0)


def test_max_drawdown_empty_is_zero():
    assert max_drawdown(pd.Series([], dtype=float)) == 0.0


# ---- calmar ------------------------------------------------------------


def test_calmar_positive():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, size=252 * 3))
    c = calmar(r)
    assert np.isfinite(c) and c > 0


def test_calmar_no_drawdown_is_inf_when_positive():
    r = pd.Series([0.001] * 252)
    assert calmar(r) == float("inf")


# ---- time_to_recovery ---------------------------------------------------


def test_time_to_recovery_known():
    """returns=[-0.5, 0.5, 0.5]. eq=[1, 0.5, 0.75, 1.125]. Trough at idx 1,
    equity reclaims 1.0 at idx 3 → recovery = 2 periods."""
    assert time_to_recovery(pd.Series([-0.5, 0.5, 0.5])) == 2


def test_time_to_recovery_never():
    """Curve stays below the initial peak forever."""
    assert time_to_recovery(pd.Series([-0.5, 0.1, 0.1])) is None


def test_time_to_recovery_no_drawdown():
    assert time_to_recovery(pd.Series([0.01, 0.02])) == 0


# ---- deflated_sharpe ----------------------------------------------------


def test_dsr_matches_closed_form_gaussian():
    sr, n_trials, sk, ku, n_obs = 0.15, 100, 0.0, 3.0, 252

    z1 = norm.ppf(1 - 1 / n_trials)
    z2 = norm.ppf(1 - 1 / (n_trials * np.e))
    expected_max_sr = (1 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
    denom = np.sqrt(1 + (ku - 1) / 4 * sr ** 2)
    z = (sr - expected_max_sr) * np.sqrt(n_obs - 1) / denom
    expected = norm.cdf(z)

    assert deflated_sharpe(sr, n_trials, sk, ku, n_obs) == pytest.approx(expected, rel=1e-9)


def test_dsr_monotone_in_sharpe():
    # sr_variance=0.01 gives a realistic per-period spread across trials
    kw = dict(n_trials=100, skew=0.0, kurt=3.0, n_obs=500, sr_variance=0.01)
    assert deflated_sharpe(0.05, **kw) < deflated_sharpe(0.15, **kw) < deflated_sharpe(0.30, **kw)


def test_dsr_decreases_with_more_trials():
    kw = dict(sharpe=0.20, skew=0.0, kurt=3.0, n_obs=500, sr_variance=0.01)
    assert deflated_sharpe(n_trials=1000, **kw) < deflated_sharpe(n_trials=10, **kw)


def test_dsr_negative_skew_hurts_when_sr_beats_threshold():
    """When SR exceeds the multiple-testing threshold, negative skew inflates
    the DSR denominator and drags DSR down. (Below the threshold the sign
    flips and negative skew accidentally helps — a formula quirk, not a
    financial-economics claim.)"""
    kw = dict(sharpe=0.5, n_trials=100, kurt=3.0, n_obs=500, sr_variance=0.01)
    assert deflated_sharpe(skew=-1.0, **kw) < deflated_sharpe(skew=0.0, **kw)


def test_dsr_rejects_n_trials_below_two():
    with pytest.raises(ValueError, match="n_trials"):
        deflated_sharpe(0.2, 1, 0.0, 3.0, 500)


def test_dsr_rejects_degenerate_denominator():
    # extreme sharpe + negative kurt drives denom_sq below zero
    with pytest.raises(ValueError, match="denominator"):
        deflated_sharpe(sharpe=10.0, n_trials=10, skew=0.0, kurt=-100.0, n_obs=100)
