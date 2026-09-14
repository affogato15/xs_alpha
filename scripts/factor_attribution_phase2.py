"""Factor attribution of the Phase 2 LightGBM top-decile portfolio.

Before adding explicit factor features in Phase 3, check whether the
Phase 2 LightGBM (net Sharpe 0.75) is a repackaged nonlinear approximation
of already-known factors (momentum, low-vol) or contains independent
signal.

Three diagnostics:

1. **Return correlation** of daily LightGBM returns vs each benchmark
   (SPY, equal_weight, momentum_12_1, low_vol).
2. **Holdings overlap** at monthly top-decile: `|Top_LGBM ∩ Top_benchmark| /
   |Top_LGBM|` per rebalance date, averaged.
3. **Factor-regression alpha**: OLS `R_LGBM_daily = α + β_M R_M + β_MOM
   R_MOM + β_VOL R_VOL + ε`. α with paired block-bootstrap 95% CI. R²
   quantifies how much of LGBM variance the benchmark set explains.

Locked-test not read.

Usage: ``uv run python scripts/factor_attribution_phase2.py``
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import build_suite, long_to_wide_close
from src.costs import apply_costs, turnover_from_weights
from src.data.ohlcv import get_ohlcv
from src.features.build import PHASE_2_FEATURES, load_or_build_feature_matrix
from src.features.targets import (
    TARGET_HORIZON,
    load_or_build_targets,
    pit_membership_matrix,
)
from src.leakage.checks import add_noise_feature
from src.models.lightgbm_regression import train_lgbm
from src.models.wfcv import walk_forward_train_eval
from src.universe.pit import get_universe, universe_union
from src.validation.splits import make_split

N_FOLDS = 5
NOISE_SEED = 42
TOP_FRAC = 0.1


def _monthly_top_decile_weights_pit(
    prices: pd.DataFrame, score: pd.DataFrame, top_frac: float, ascending: bool = False
) -> pd.DataFrame:
    monthly = score.groupby(pd.Grouper(freq="ME")).last()

    def _row(row: pd.Series) -> pd.Series:
        pit_members = set(get_universe(row.name.date()))
        valid = row.dropna()
        valid = valid[valid.index.isin(pit_members)]
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_frac))
        selected = valid.nsmallest(k) if ascending else valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[selected.index] = 1.0 / len(selected)
        return w

    monthly_w = monthly.apply(_row, axis=1)
    return monthly_w.reindex(prices.index, method="ffill").shift(1)


def _monthly_top_decile_holdings(
    score: pd.DataFrame, top_frac: float, ascending: bool = False
) -> pd.Series:
    """Return `{month_end_timestamp: set(tickers)}` of the top-decile pick."""
    monthly = score.groupby(pd.Grouper(freq="ME")).last()
    out = {}
    for d in monthly.index:
        row = monthly.loc[d]
        pit = set(get_universe(d.date()))
        valid = row.dropna()
        valid = valid[valid.index.isin(pit)]
        if len(valid) == 0:
            out[d] = set()
            continue
        k = max(1, int(len(valid) * top_frac))
        sel = valid.nsmallest(k) if ascending else valid.nlargest(k)
        out[d] = set(sel.index.tolist())
    return pd.Series(out)


def _ols_alpha_beta(
    y: pd.Series, X: pd.DataFrame
) -> tuple[float, pd.Series, float, np.ndarray]:
    """Return (alpha_daily, betas, r_squared, residuals)."""
    yn = y.to_numpy()
    Xn = X.to_numpy()
    A = np.column_stack([np.ones(len(Xn)), Xn])
    coef, *_ = np.linalg.lstsq(A, yn, rcond=None)
    alpha = float(coef[0])
    betas = pd.Series(coef[1:], index=X.columns, name="beta")
    y_hat = A @ coef
    resid = yn - y_hat
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((yn - yn.mean()) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return alpha, betas, r2, resid


def _bootstrap_alpha_ci(
    y: pd.Series, X: pd.DataFrame, n_iters: int = 2000, block_len: int = 5, seed: int = 0
) -> tuple[float, float]:
    """Block-bootstrap 95% CI on OLS alpha by resampling (y, X) rows jointly."""
    yn = y.to_numpy()
    Xn = X.to_numpy()
    n = len(yn)
    n_blocks = int(np.ceil(n / block_len))
    max_start = n - block_len + 1
    rng = np.random.default_rng(seed)
    alphas = np.empty(n_iters)
    for i in range(n_iters):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        y_s = yn[idx]
        X_s = Xn[idx]
        A = np.column_stack([np.ones(len(X_s)), X_s])
        coef, *_ = np.linalg.lstsq(A, y_s, rcond=None)
        alphas[i] = coef[0]
    return float(np.percentile(alphas, 2.5)), float(np.percentile(alphas, 97.5))


def run() -> dict:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()

    features = load_or_build_feature_matrix(prices, volume, feature_names=PHASE_2_FEATURES)
    pit = pit_membership_matrix(prices.index, list(prices.columns))
    targets_df = load_or_build_targets(prices, pit_membership=pit)
    target = targets_df[f"target_h{TARGET_HORIZON}"]
    features = add_noise_feature(features, seed=NOISE_SEED)

    split = make_split(prices.index)
    dev_dates = prices.index[np.concatenate([split.train, split.val])]

    print("Rerunning Phase 2 LightGBM WFCV to recover OOS predictions ...")
    lgbm_result = walk_forward_train_eval(
        features, target, dev_dates,
        train_fn=lambda X, y: train_lgbm(X, y),
        n_folds=N_FOLDS,
        forward_horizon=TARGET_HORIZON,
        embargo=TARGET_HORIZON,
        label="phase3_attribution_lgbm",
        importance_attr="feature_importances_",
    )

    # LGBM top-decile monthly portfolio
    score_wide = lgbm_result.val_predictions.unstack("ticker")
    lgbm_weights = _monthly_top_decile_weights_pit(prices, score_wide, TOP_FRAC)
    daily_r = prices.pct_change(fill_method=None)
    lgbm_returns = (lgbm_weights * daily_r).sum(axis=1, skipna=True)
    first_active = lgbm_weights.notna().any(axis=1).idxmax() if lgbm_weights.notna().any().any() else None
    if first_active is not None:
        lgbm_returns = lgbm_returns.loc[lgbm_returns.index >= first_active]
    lgbm_turn = turnover_from_weights(lgbm_weights.dropna(how="all"))
    lgbm_turn = lgbm_turn.reindex(lgbm_returns.index).fillna(0.0)
    lgbm_net = apply_costs(lgbm_returns, lgbm_turn)
    dev_mask = lgbm_net.index.isin(dev_dates)
    lgbm_net = lgbm_net.loc[dev_mask]

    print("Building benchmark suite ...")
    snapshot_tickers = get_universe(date.today())
    suite = build_suite(snapshot_tickers, start, end)
    benchmarks_dev = {name: s.loc[s.index.isin(dev_dates)] for name, s in suite.items()}

    # ---- (1) Return correlations ----
    joined = pd.concat({"lgbm": lgbm_net, **benchmarks_dev}, axis=1).dropna()
    corr_matrix = joined.corr()
    lgbm_corrs = corr_matrix["lgbm"].drop("lgbm").sort_values(ascending=False)

    print("\n" + "=" * 74)
    print("Phase 2 LightGBM: factor attribution")
    print("=" * 74)
    print(f"\n[1/3] Daily-return correlation with benchmarks")
    for name, c in lgbm_corrs.items():
        print(f"  {name:<20s} {c:+.3f}")

    # ---- (2) Holdings overlap ----
    # Compute LGBM monthly holdings + momentum + low_vol monthly holdings
    lgbm_holdings = _monthly_top_decile_holdings(score_wide, TOP_FRAC)
    mom_signal = np.log(prices.shift(21) / prices.shift(252))
    mom_holdings = _monthly_top_decile_holdings(mom_signal, TOP_FRAC)
    vol_signal = np.log(prices / prices.shift(1)).rolling(20).std()   # 20d realized vol
    lowvol_holdings = _monthly_top_decile_holdings(vol_signal, 0.2, ascending=True)

    # Overlaps per month-end (restrict to dev window)
    dev_month_ends = pd.DatetimeIndex(sorted(set(lgbm_holdings.index) & set(mom_holdings.index)))
    dev_month_ends = dev_month_ends[dev_month_ends.isin(pd.DatetimeIndex(dev_dates).to_period("M").to_timestamp("M"))
                                     | dev_month_ends.isin(dev_dates)]
    # simpler filter: any month-end in dev range
    dev_month_ends = dev_month_ends[
        (dev_month_ends >= dev_dates.min()) & (dev_month_ends <= dev_dates.max())
    ]

    ov_mom, ov_lowvol = [], []
    for d in dev_month_ends:
        lgbm_set = lgbm_holdings.get(d, set())
        if not lgbm_set:
            continue
        mom_set = mom_holdings.get(d, set())
        vol_set = lowvol_holdings.get(d, set())
        ov_mom.append(len(lgbm_set & mom_set) / len(lgbm_set))
        ov_lowvol.append(len(lgbm_set & vol_set) / len(lgbm_set))

    mean_ov_mom = float(np.mean(ov_mom)) if ov_mom else float("nan")
    mean_ov_lowvol = float(np.mean(ov_lowvol)) if ov_lowvol else float("nan")

    print(f"\n[2/3] Holdings overlap at monthly rebalances ({len(ov_mom)} months)")
    print(f"  |LGBM ∩ momentum_12_1_top10| / |LGBM|:  {mean_ov_mom:.1%}")
    print(f"  |LGBM ∩ low_vol_bottom20|   / |LGBM|:  {mean_ov_lowvol:.1%}")

    # ---- (3) Factor regression ----
    reg_df = pd.concat(
        {
            "lgbm": lgbm_net,
            "spy": benchmarks_dev["spy"],
            "momentum_12_1": benchmarks_dev["momentum_12_1"],
            "low_vol": benchmarks_dev["low_vol"],
        },
        axis=1,
    ).dropna()

    y = reg_df["lgbm"]
    X = reg_df[["spy", "momentum_12_1", "low_vol"]]
    alpha, betas, r2, _ = _ols_alpha_beta(y, X)
    alpha_annual = alpha * 252
    print(f"\n[3/3] Factor regression: R_LGBM_daily = α + β_M·R_SPY + β_MOM·R_MOM + β_VOL·R_VOL + ε")
    print(f"  n obs        = {len(y):,}")
    print(f"  R²           = {r2:.4f}")
    print(f"  α (daily)    = {alpha:+.6f}")
    print(f"  α (annual)   = {alpha_annual:+.4f}  ({alpha_annual * 100:+.2f}% p.a.)")
    for name, b in betas.items():
        print(f"  β_{name:<14s} = {b:+.4f}")

    ci_low, ci_high = _bootstrap_alpha_ci(y, X, n_iters=2000, block_len=5)
    ann_ci = (ci_low * 252, ci_high * 252)
    print(f"  α 95% CI (annual): [{ann_ci[0]*100:+.2f}%, {ann_ci[1]*100:+.2f}%]")
    excludes_zero = ci_low * ci_high > 0
    print(f"  Alpha CI {'EXCLUDES' if excludes_zero else 'INCLUDES'} zero → "
          f"{'independent signal detected' if excludes_zero else 'no independent alpha at 95% level'}")

    payload = {
        "return_correlations": lgbm_corrs.to_dict(),
        "holdings_overlap": {
            "with_momentum_12_1_top10": mean_ov_mom,
            "with_low_vol_bottom20": mean_ov_lowvol,
            "n_months": len(ov_mom),
        },
        "factor_regression": {
            "n_obs": len(y),
            "r_squared": r2,
            "alpha_daily": alpha,
            "alpha_annual": alpha_annual,
            "alpha_annual_ci_95": [ann_ci[0], ann_ci[1]],
            "betas": betas.to_dict(),
            "alpha_ci_excludes_zero": bool(excludes_zero),
        },
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase3_lgbm_attribution.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nResults written to {out_path.name}")
    return payload


if __name__ == "__main__":
    run()
