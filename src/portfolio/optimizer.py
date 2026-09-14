"""Mean-variance portfolio optimizer via `cvxpy`.

Solves, per rebalance date:

    max_w  Σ w_i · score_i
    s.t.   sum(w) = 1                                (fully invested)
           w_i ≥ 0                                    (long-only)
           w_i ≤ max_weight                           (concentration)
           Σ_{i ∈ S} w_i ≤ max_sector_frac            (sector cap, per sector)
           |Σ w_i · β_i − β_target| ≤ β_tol           (beta band)
           Σ w_i^2 · σ_i^2 ≤ σ_max^2                  (portfolio vol,
                                                       diagonal approx.)
           Σ |w_i − prev_w_i| ≤ 2 · max_turnover      (L1 turnover)

Diagonal-covariance approximation understates true portfolio vol
(ignores positive correlations across equities) — a Phase 4
simplification documented in `docs/phase4.md`.

Three `objective` modes for the linear score term:

- `raw`: use predictions directly. Phase 4.0 documented that boosted-
  tree magnitudes are poorly calibrated → this often underperforms.
- `rank`: use per-date percentile rank of predictions. Robust to
  magnitude noise. **Default and recommended.**
- `zscore`: standardised prediction score. Middle ground.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd

Objective = Literal["raw", "rank", "zscore"]


@dataclass
class PortfolioConfig:
    max_weight: float | None = 0.05
    max_sector_frac: float | None = 0.25
    beta_target: float | None = 1.0
    beta_tol: float | None = 0.2
    sigma_max: float | None = 0.25              # annualised
    max_turnover: float | None = 0.30
    long_only: bool = True
    fully_invested: bool = True


def _score_vector(predictions: pd.Series, objective: Objective) -> np.ndarray:
    if objective == "raw":
        return predictions.to_numpy()
    if objective == "rank":
        return predictions.rank(pct=True).to_numpy()
    if objective == "zscore":
        std = predictions.std(ddof=1)
        if std == 0 or np.isnan(std):
            return np.zeros(len(predictions))
        return ((predictions - predictions.mean()) / std).to_numpy()
    raise ValueError(f"unknown objective {objective!r}")


def mean_variance_solve(
    predictions: pd.Series,
    sigmas: pd.Series | None = None,
    betas: pd.Series | None = None,
    sector_map: dict[str, str] | None = None,
    prev_weights: pd.Series | None = None,
    config: PortfolioConfig | None = None,
    objective: Objective = "rank",
) -> pd.Series:
    """Solve one date's MV optimization. Returns weights indexed by
    the same tickers as `predictions` (NaN predictions dropped).
    """
    cfg = config or PortfolioConfig()
    tickers = predictions.dropna().index
    n = len(tickers)
    if n == 0:
        return pd.Series(dtype=float)

    preds = predictions.loc[tickers]
    score = _score_vector(preds, objective)
    w = cp.Variable(n)
    constraints: list[cp.Constraint] = []

    if cfg.long_only:
        constraints.append(w >= 0)
    if cfg.fully_invested:
        constraints.append(cp.sum(w) == 1)

    if cfg.max_weight is not None:
        constraints.append(w <= cfg.max_weight)

    if cfg.max_sector_frac is not None and sector_map is not None:
        sec = pd.Series([sector_map.get(t, "__UNKNOWN__") for t in tickers], index=tickers)
        for s in sec.unique():
            if s == "__UNKNOWN__":
                continue
            mask = (sec == s).to_numpy(dtype=float)
            constraints.append(mask @ w <= cfg.max_sector_frac)

    if cfg.beta_target is not None and betas is not None:
        b = betas.reindex(tickers).fillna(1.0).to_numpy()
        pb = b @ w
        tol = cfg.beta_tol if cfg.beta_tol is not None else 0.0
        constraints.append(pb <= cfg.beta_target + tol)
        constraints.append(pb >= cfg.beta_target - tol)

    if cfg.sigma_max is not None and sigmas is not None:
        s = sigmas.reindex(tickers).fillna(1.0).to_numpy()
        constraints.append(cp.sum_squares(cp.multiply(s, w)) <= cfg.sigma_max ** 2)

    if cfg.max_turnover is not None and prev_weights is not None:
        prev_al = prev_weights.reindex(tickers).fillna(0.0).to_numpy()
        constraints.append(cp.norm(w - prev_al, 1) <= 2 * cfg.max_turnover)

    problem = cp.Problem(cp.Maximize(score @ w), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except Exception:
        try:
            problem.solve()
        except Exception:
            return _fallback(prev_weights, tickers)

    if w.value is None or problem.status not in {"optimal", "optimal_inaccurate"}:
        return _fallback(prev_weights, tickers)

    return pd.Series(w.value, index=tickers, name="weight")


def _fallback(prev_weights: pd.Series | None, tickers: pd.Index) -> pd.Series:
    """When the solver fails: hold the previous weights (reindexed) or a
    uniform allocation as a last resort."""
    if prev_weights is not None and not prev_weights.empty:
        return prev_weights.reindex(tickers).fillna(0.0)
    return pd.Series(1.0 / len(tickers), index=tickers, name="weight")
