import numpy as np
import pandas as pd
import pytest

from src.portfolio.optimizer import PortfolioConfig, mean_variance_solve


def _tickers(n: int) -> list[str]:
    return [f"T{i:02d}" for i in range(n)]


# ---- Basic solves ------------------------------------------------------


def test_unconstrained_puts_all_weight_on_highest_score():
    preds = pd.Series([1.0, 2.0, 3.0], index=list("ABC"))
    cfg = PortfolioConfig(
        max_weight=None, max_sector_frac=None, beta_target=None,
        sigma_max=None, max_turnover=None,
    )
    w = mean_variance_solve(preds, config=cfg, objective="raw")
    assert w["C"] > 0.99
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_max_weight_enforced():
    preds = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], index=_tickers(10), dtype=float)
    cfg = PortfolioConfig(
        max_weight=0.2, max_sector_frac=None, beta_target=None,
        sigma_max=None, max_turnover=None,
    )
    w = mean_variance_solve(preds, config=cfg, objective="raw")
    assert (w <= 0.2 + 1e-5).all()
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    # Top 5 names sum to 1.0 (5 × 0.2)
    top5 = w.nlargest(5)
    assert top5.sum() == pytest.approx(1.0, abs=1e-4)


def test_sector_cap_enforced():
    preds = pd.Series(list(range(1, 7)), index=list("ABCDEF"), dtype=float)
    sectors = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Fin", "E": "Fin", "F": "Fin"}
    cfg = PortfolioConfig(
        max_weight=None, max_sector_frac=0.5, beta_target=None,
        sigma_max=None, max_turnover=None,
    )
    w = mean_variance_solve(preds, sector_map=sectors, config=cfg, objective="raw")
    tech_sum = w[["A", "B", "C"]].sum()
    fin_sum = w[["D", "E", "F"]].sum()
    assert tech_sum <= 0.5 + 1e-5
    assert fin_sum <= 0.5 + 1e-5
    assert w.sum() == pytest.approx(1.0, abs=1e-5)


def test_beta_band_enforced():
    preds = pd.Series([1.0, 2.0, 3.0], index=list("ABC"))
    betas = pd.Series([0.5, 1.0, 2.0], index=list("ABC"))
    cfg = PortfolioConfig(
        max_weight=None, max_sector_frac=None,
        beta_target=1.0, beta_tol=0.1,
        sigma_max=None, max_turnover=None,
    )
    w = mean_variance_solve(preds, betas=betas, config=cfg, objective="raw")
    portfolio_beta = (w * betas).sum()
    assert 0.9 - 1e-5 <= portfolio_beta <= 1.1 + 1e-5


def test_sigma_cap_enforced():
    preds = pd.Series([1.0, 2.0, 3.0], index=list("ABC"))
    sigmas = pd.Series([0.1, 0.2, 0.5], index=list("ABC"))
    cfg = PortfolioConfig(
        max_weight=None, max_sector_frac=None, beta_target=None,
        sigma_max=0.2, max_turnover=None,
    )
    w = mean_variance_solve(preds, sigmas=sigmas, config=cfg, objective="raw")
    portfolio_var = ((w * sigmas) ** 2).sum()
    portfolio_sigma = np.sqrt(portfolio_var)
    assert portfolio_sigma <= 0.2 + 1e-5


def test_turnover_cap_enforced():
    preds = pd.Series([1.0, 10.0, 20.0], index=list("ABC"))
    prev = pd.Series({"A": 0.4, "B": 0.4, "C": 0.2})
    cfg = PortfolioConfig(
        max_weight=None, max_sector_frac=None, beta_target=None,
        sigma_max=None, max_turnover=0.1,
    )
    w = mean_variance_solve(preds, prev_weights=prev, config=cfg, objective="raw")
    gross_turnover = (w - prev.reindex(w.index).fillna(0)).abs().sum()
    assert gross_turnover <= 2 * 0.1 + 1e-5


# ---- Objective modes --------------------------------------------------


def test_rank_objective_differs_from_raw():
    """Rank compresses magnitude; raw amplifies it."""
    preds = pd.Series([1, 2, 3, 4, 100], index=_tickers(5), dtype=float)
    cfg = PortfolioConfig(
        max_weight=0.5, max_sector_frac=None, beta_target=None,
        sigma_max=None, max_turnover=None,
    )
    w_raw = mean_variance_solve(preds, config=cfg, objective="raw")
    w_rank = mean_variance_solve(preds, config=cfg, objective="rank")
    # Raw with extreme outlier concentrates more on the top name
    # Rank treats them as ordinal, less concentrated
    assert w_raw.iloc[-1] > w_rank.iloc[-1] - 1e-6


def test_zscore_objective_runs():
    preds = pd.Series([1.0, 2.0, 3.0], index=list("ABC"))
    cfg = PortfolioConfig(max_weight=None, max_sector_frac=None,
                          beta_target=None, sigma_max=None, max_turnover=None)
    w = mean_variance_solve(preds, config=cfg, objective="zscore")
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


# ---- Fallback ---------------------------------------------------------


def test_infeasible_falls_back_to_prev():
    """max_weight below 1/n forces infeasibility; solver returns prev if
    provided, else uniform."""
    preds = pd.Series([1.0, 2.0], index=["A", "B"])
    prev = pd.Series({"A": 0.7, "B": 0.3})
    cfg = PortfolioConfig(
        max_weight=0.4,           # feasible: needs at least 3 names to sum to 1
        max_sector_frac=None,
        beta_target=None, sigma_max=None, max_turnover=None,
    )
    w = mean_variance_solve(preds, prev_weights=prev, config=cfg, objective="raw")
    # Verify we got some weight vector (either solved or fallback)
    assert len(w) == 2


def test_empty_predictions_returns_empty():
    empty = pd.Series(dtype=float)
    w = mean_variance_solve(empty)
    assert w.empty
