import numpy as np
import pandas as pd
import pytest

from src.portfolio.constraints import (
    beta_neutralize,
    cap_by_sector,
    cap_single_name,
    limit_turnover,
)


# ---- cap_single_name ---------------------------------------------------


def test_cap_single_name_no_change_when_within_limit():
    w = pd.Series({"A": 0.03, "B": 0.03, "C": 0.04})
    out = cap_single_name(w, max_weight=0.05)
    pd.testing.assert_series_equal(out, w, check_names=False)


def test_cap_single_name_clips_and_redistributes():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    out = cap_single_name(w, max_weight=0.4)
    # A clipped to 0.4, excess 0.1 redistributed to B and C proportionally
    assert out["A"] == pytest.approx(0.4)
    # B and C shared the 0.1 in proportion 0.3:0.2 = 3:2 → +0.06, +0.04
    assert out["B"] == pytest.approx(0.36)
    assert out["C"] == pytest.approx(0.24)
    assert out.sum() == pytest.approx(1.0)


def test_cap_single_name_idempotent():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    once = cap_single_name(w, max_weight=0.4)
    twice = cap_single_name(once, max_weight=0.4)
    pd.testing.assert_series_equal(once, twice, atol=1e-9)


def test_cap_single_name_rejects_bad_max():
    with pytest.raises(ValueError, match="max_weight"):
        cap_single_name(pd.Series({"A": 1.0}), max_weight=0)


# ---- cap_by_sector -----------------------------------------------------


def test_cap_by_sector_no_change_when_within_limit():
    w = pd.Series({"A": 0.2, "B": 0.2, "X": 0.2, "Y": 0.2, "Z": 0.2})
    sectors = {"A": "Tech", "B": "Tech", "X": "Fin", "Y": "Fin", "Z": "Fin"}
    out = cap_by_sector(w, sectors, max_sector_frac=0.6)
    pd.testing.assert_series_equal(out, w, check_names=False)


def test_cap_by_sector_scales_only_over_cap_sector():
    """One sector over cap, another within — scale only the over one."""
    w = pd.Series({"A": 0.3, "B": 0.2, "X": 0.2, "Y": 0.1, "Z": 0.05, "W": 0.15})
    sectors = {"A": "Tech", "B": "Tech",         # Tech = 0.5 (over 0.4 cap)
               "X": "Fin", "Y": "Fin",           # Fin = 0.3 (under)
               "Z": "Cons", "W": "Cons"}          # Cons = 0.2 (under)
    out = cap_by_sector(w, sectors, max_sector_frac=0.4)
    tech_sum = out["A"] + out["B"]
    fin_sum = out["X"] + out["Y"]
    cons_sum = out["Z"] + out["W"]
    assert tech_sum == pytest.approx(0.4)   # capped
    assert fin_sum == pytest.approx(0.3)    # unchanged
    assert cons_sum == pytest.approx(0.2)   # unchanged
    # Tech internal ratio preserved: 0.3:0.2 = 3:2
    assert out["A"] / out["B"] == pytest.approx(0.3 / 0.2)
    # Sum drops 0.1 to 0.9 (cash residual)
    assert out.sum() == pytest.approx(0.9)


def test_cap_by_sector_two_over_cap_produces_cash_residual():
    """Two sectors both over cap → both scaled down independently."""
    w = pd.Series({"A": 0.3, "B": 0.2, "X": 0.3, "Y": 0.2})
    sectors = {"A": "Tech", "B": "Tech", "X": "Fin", "Y": "Fin"}
    out = cap_by_sector(w, sectors, max_sector_frac=0.4)
    tech_sum = out["A"] + out["B"]
    fin_sum = out["X"] + out["Y"]
    assert tech_sum == pytest.approx(0.4)
    assert fin_sum == pytest.approx(0.4)
    # Total = 0.8 → 0.2 cash residual
    assert out.sum() == pytest.approx(0.8)


def test_cap_by_sector_idempotent():
    w = pd.Series({"A": 0.4, "B": 0.3, "X": 0.15, "Y": 0.15})
    sectors = {"A": "Tech", "B": "Tech", "X": "Fin", "Y": "Fin"}
    once = cap_by_sector(w, sectors, max_sector_frac=0.5)
    twice = cap_by_sector(once, sectors, max_sector_frac=0.5)
    pd.testing.assert_series_equal(once, twice, atol=1e-9)


# ---- limit_turnover ----------------------------------------------------


def test_limit_turnover_no_change_when_under_cap():
    prev = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.55, "B": 0.45})
    out = limit_turnover(prev, target, max_turnover=0.2)
    pd.testing.assert_series_equal(out, target, check_names=False)


def test_limit_turnover_partial_move_when_over_cap():
    prev = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.0, "B": 1.0})   # gross turnover = 1.0
    out = limit_turnover(prev, target, max_turnover=0.2)
    # 0.2 / 1.0 = 0.2 of the way toward target
    assert out["A"] == pytest.approx(0.5 - 0.1)
    assert out["B"] == pytest.approx(0.5 + 0.1)
    assert out.sum() == pytest.approx(1.0)


def test_limit_turnover_zero_cap_freezes():
    prev = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.9, "B": 0.1})
    out = limit_turnover(prev, target, max_turnover=0.0)
    pd.testing.assert_series_equal(out, prev, check_names=False)


def test_limit_turnover_aligns_different_universes():
    """New universe adds C, drops nothing — should still work."""
    prev = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.4, "B": 0.4, "C": 0.2})
    out = limit_turnover(prev, target, max_turnover=1.0)
    assert set(out.index) >= set(target.index)


# ---- beta_neutralize --------------------------------------------------


def test_beta_neutralize_no_change_when_within_tolerance():
    w = pd.Series({"A": 0.5, "B": 0.5})
    betas = pd.Series({"A": 1.0, "B": 1.1})   # portfolio β = 1.05
    out = beta_neutralize(w, betas, target_beta=1.0, tolerance=0.2)
    pd.testing.assert_series_equal(out, w, check_names=False)


def test_beta_neutralize_scales_toward_target():
    """Portfolio β = 1.5, target 1.0 with 0-tolerance → scale down to 2/3."""
    w = pd.Series({"A": 0.5, "B": 0.5})
    betas = pd.Series({"A": 1.4, "B": 1.6})   # portfolio β = 1.5
    out = beta_neutralize(w, betas, target_beta=1.0, tolerance=0.0)
    # scale = 1.0 / 1.5 = 0.667
    assert out["A"] == pytest.approx(0.5 * (1.0 / 1.5))
    assert out["B"] == pytest.approx(0.5 * (1.0 / 1.5))
    # Sum less than 1 → the rest is implicit cash
    assert out.sum() == pytest.approx(1.0 / 1.5)


def test_beta_neutralize_caps_at_fully_invested():
    """Scale > 1 (needing leverage) is capped at max_scale."""
    w = pd.Series({"A": 0.5, "B": 0.5})   # sum = 1.0
    betas = pd.Series({"A": 0.5, "B": 0.5})   # portfolio β = 0.5
    out = beta_neutralize(w, betas, target_beta=1.5, tolerance=0.0)
    # Naive scale = 1.5 / 0.5 = 3, but max = 1 / sum(w) = 1
    assert out.sum() <= 1.0 + 1e-9


def test_beta_neutralize_empty_weights():
    out = beta_neutralize(pd.Series(dtype=float), pd.Series(dtype=float))
    assert out.empty
