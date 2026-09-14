"""Phase 2 end-to-end smoke: ridge and LightGBM on the same features, targets,
walk-forward CV, and benchmark set. Wraps every 2.A–2.F piece into one report.

Outputs:
- Aggregate IC per model with block-bootstrap 95% CI.
- Top-decile monthly-rebalanced portfolio Sharpe (gross and net of costs)
  with block-bootstrap 95% CI on net Sharpe.
- Deflated Sharpe using empirical sr_variance across walk-forward folds.
- Placebo-strategy percentile per model.
- Full benchmark comparison table.

`locked_test` is not read anywhere below.

Usage: ``uv run python scripts/smoke_phase2.py``
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import benchmark_report, build_suite, long_to_wide_close
from src.costs import apply_costs, turnover_from_weights
from src.data.ohlcv import get_ohlcv
from src.features.build import PHASE_2_FEATURES, load_or_build_feature_matrix
from src.features.targets import (
    TARGET_HORIZON,
    load_or_build_targets,
    pit_membership_matrix,
)
from src.leakage.checks import NOISE_COLUMN, add_noise_feature
from src.metrics.bootstrap import block_bootstrap_ic, block_bootstrap_sharpe
from src.metrics.placebo import placebo_strategy_test
from src.metrics.portfolio import deflated_sharpe, max_drawdown, sharpe
from src.models.lightgbm_regression import train_lgbm
from src.models.ridge import train_ridge
from src.models.wfcv import walk_forward_train_eval
from src.universe.pit import get_universe, universe_union
from src.validation.splits import make_split

N_FOLDS = 5
TOP_FRAC = 0.1
NOISE_SEED = 42
BOOTSTRAP_N = 2000
PLACEBO_N_RIDGE = 30
PLACEBO_N_LGBM = 10
PLACEBO_LGBM_ROUNDS = 50   # fewer boosting rounds → placebo runs finish in reasonable time


def _monthly_top_decile_weights_pit(
    prices: pd.DataFrame, score: pd.DataFrame, top_frac: float
) -> pd.DataFrame:
    monthly_score = score.groupby(pd.Grouper(freq="ME")).last()

    def _row(row: pd.Series) -> pd.Series:
        pit_members = set(get_universe(row.name.date()))
        valid = row.dropna()
        valid = valid[valid.index.isin(pit_members)]
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_frac))
        top = valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[top.index] = 1.0 / len(top)
        return w

    monthly_w = monthly_score.apply(_row, axis=1)
    return monthly_w.reindex(prices.index, method="ffill").shift(1)


def _portfolio_from_preds(
    val_predictions: pd.Series, prices: pd.DataFrame, dev_dates: pd.DatetimeIndex
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (gross, net, turnover) for a top-decile monthly portfolio driven by preds."""
    score_wide = val_predictions.unstack("ticker")
    weights = _monthly_top_decile_weights_pit(prices, score_wide, top_frac=TOP_FRAC)
    daily_r = prices.pct_change(fill_method=None)
    gross = (weights * daily_r).sum(axis=1, skipna=True)
    first_active = weights.notna().any(axis=1).idxmax() if weights.notna().any().any() else None
    if first_active is not None:
        gross = gross.loc[gross.index >= first_active]
    turnover = turnover_from_weights(weights.dropna(how="all"))
    turnover = turnover.reindex(gross.index).fillna(0.0)
    net = apply_costs(gross, turnover)
    mask = gross.index.isin(dev_dates)
    return gross.loc[mask], net.loc[mask], turnover.loc[mask]


def _dsr_for_strategy(
    net_returns: pd.Series, per_fold_ic: list[float], n_trials: int
) -> float:
    r = net_returns.dropna().to_numpy()
    if len(r) < 2:
        return float("nan")
    std = r.std(ddof=1)
    if std == 0:
        return float("nan")
    per_period_sharpe = float(r.mean() / std)
    skew = float(pd.Series(r).skew())
    excess_kurt = float(pd.Series(r).kurt())  # pandas returns EXCESS kurt
    kurt = excess_kurt + 3.0
    finite_ics = [x for x in per_fold_ic if np.isfinite(x)]
    sr_var = float(np.var(finite_ics, ddof=1)) if len(finite_ics) >= 2 else 1.0
    sr_var = max(sr_var, 1e-8)
    return deflated_sharpe(
        sharpe=per_period_sharpe,
        n_trials=n_trials,
        skew=skew,
        kurt=kurt,
        n_obs=len(r),
        sr_variance=sr_var,
    )


def run(verbose: bool = True) -> dict[str, Any]:
    def say(msg: str = "") -> None:
        if verbose:
            print(msg)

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
    dev_positions = np.concatenate([split.train, split.val])
    dev_dates = prices.index[dev_positions]

    say("=" * 74)
    say(f"Phase 2 smoke — ridge vs LightGBM on {len(features.columns)} features")
    say(f"                TARGET_HORIZON={TARGET_HORIZON}, {N_FOLDS} folds, {len(dev_dates)} dev days")
    say(f"                {dates_range_str(dev_dates)}")
    say("=" * 74)

    # ---- Walk-forward ----
    say("\n[1/5] Walk-forward CV")
    say("  Training ridge (5 folds) ...")
    ridge_result = walk_forward_train_eval(
        features, target, dev_dates,
        train_fn=lambda X, y: train_ridge(X, y),
        n_folds=N_FOLDS,
        forward_horizon=TARGET_HORIZON,
        embargo=TARGET_HORIZON,
        label="phase2_smoke_ridge",
    )
    say("  Training LightGBM (5 folds) ...")
    lgbm_result = walk_forward_train_eval(
        features, target, dev_dates,
        train_fn=lambda X, y: train_lgbm(X, y),
        n_folds=N_FOLDS,
        forward_horizon=TARGET_HORIZON,
        embargo=TARGET_HORIZON,
        label="phase2_smoke_lgbm",
        importance_attr="feature_importances_",
    )

    # ---- IC + bootstrap CI ----
    say("\n[2/5] IC and bootstrap CIs")
    ic_bs_ridge = block_bootstrap_ic(
        ridge_result.val_predictions,
        target.loc[ridge_result.val_predictions.index],
        n_iters=BOOTSTRAP_N,
    )
    ic_bs_lgbm = block_bootstrap_ic(
        lgbm_result.val_predictions,
        target.loc[lgbm_result.val_predictions.index],
        n_iters=BOOTSTRAP_N,
    )
    say(
        f"  Ridge IC:    {ridge_result.aggregate_ic_mean:+.4f}  "
        f"[{ic_bs_ridge.ci_low:+.4f}, {ic_bs_ridge.ci_high:+.4f}]  "
        f"(t={ridge_result.aggregate_ic_tstat:+.2f})"
    )
    say(
        f"  LightGBM IC: {lgbm_result.aggregate_ic_mean:+.4f}  "
        f"[{ic_bs_lgbm.ci_low:+.4f}, {ic_bs_lgbm.ci_high:+.4f}]  "
        f"(t={lgbm_result.aggregate_ic_tstat:+.2f})"
    )

    # ---- Portfolio construction ----
    say("\n[3/5] Portfolio construction (top-decile monthly, PIT-restricted)")
    ridge_gross, ridge_net, ridge_turn = _portfolio_from_preds(
        ridge_result.val_predictions, prices, dev_dates
    )
    lgbm_gross, lgbm_net, lgbm_turn = _portfolio_from_preds(
        lgbm_result.val_predictions, prices, dev_dates
    )

    say(f"  Ridge:    gross Sharpe={sharpe(ridge_gross):+.2f}  net Sharpe={sharpe(ridge_net):+.2f}  "
        f"MDD={max_drawdown(ridge_net):.2%}  turnover={ridge_turn.mean():.3f}")
    say(f"  LightGBM: gross Sharpe={sharpe(lgbm_gross):+.2f}  net Sharpe={sharpe(lgbm_net):+.2f}  "
        f"MDD={max_drawdown(lgbm_net):.2%}  turnover={lgbm_turn.mean():.3f}")

    sharpe_bs_ridge = block_bootstrap_sharpe(ridge_net, n_iters=BOOTSTRAP_N, block_len=5)
    sharpe_bs_lgbm = block_bootstrap_sharpe(lgbm_net, n_iters=BOOTSTRAP_N, block_len=5)
    say(f"  Ridge net Sharpe 95% CI:    [{sharpe_bs_ridge.ci_low:+.2f}, {sharpe_bs_ridge.ci_high:+.2f}]")
    say(f"  LightGBM net Sharpe 95% CI: [{sharpe_bs_lgbm.ci_low:+.2f}, {sharpe_bs_lgbm.ci_high:+.2f}]")

    ridge_dsr = _dsr_for_strategy(ridge_net, ridge_result.per_fold_ic_mean, n_trials=2)
    lgbm_dsr = _dsr_for_strategy(lgbm_net, lgbm_result.per_fold_ic_mean, n_trials=2)
    say(f"  Ridge DSR:    {ridge_dsr:.3f}")
    say(f"  LightGBM DSR: {lgbm_dsr:.3f}")

    # ---- Placebo ----
    say("\n[4/5] Placebo-strategy test")
    dev_cut = int(len(dev_dates) * 0.8)
    train_dates = dev_dates[:dev_cut]
    val_dates = dev_dates[dev_cut:]
    train_mask = features.index.get_level_values("date").isin(train_dates)
    val_mask = features.index.get_level_values("date").isin(val_dates)
    joined = features.join(target.rename("__t__"), how="inner").dropna()
    X_train = joined.loc[joined.index.get_level_values("date").isin(train_dates)]
    X_val = joined.loc[joined.index.get_level_values("date").isin(val_dates)]
    y_train = X_train["__t__"]
    y_val = X_val["__t__"]
    X_train = X_train.drop(columns=["__t__"])
    X_val = X_val.drop(columns=["__t__"])
    say(f"  train n={len(X_train):,}, val n={len(X_val):,}")

    ridge_placebo = placebo_strategy_test(
        lambda X, y: train_ridge(X, y),
        X_train, y_train, X_val, y_val,
        n_iters=PLACEBO_N_RIDGE,
    )
    lgbm_placebo = placebo_strategy_test(
        lambda X, y: train_lgbm(X, y, num_boost_round=PLACEBO_LGBM_ROUNDS),
        X_train, y_train, X_val, y_val,
        n_iters=PLACEBO_N_LGBM,
    )
    say(f"  Ridge placebo:    real IC={ridge_placebo.real:+.4f}  "
        f"percentile={ridge_placebo.percentile:.1%}  p={ridge_placebo.p_value:.3f}  "
        f"(n_iters={PLACEBO_N_RIDGE})")
    say(f"  LightGBM placebo: real IC={lgbm_placebo.real:+.4f}  "
        f"percentile={lgbm_placebo.percentile:.1%}  p={lgbm_placebo.p_value:.3f}  "
        f"(n_iters={PLACEBO_N_LGBM})")

    # ---- Benchmarks ----
    say("\n[5/5] Benchmark comparison (dev window)")
    snapshot_tickers = get_universe(date.today())
    suite = build_suite(snapshot_tickers, start, end)
    benchmarks_dev = {name: s.loc[s.index.isin(dev_dates)] for name, s in suite.items()}
    combined = {"ridge": ridge_net, "lgbm": lgbm_net, **benchmarks_dev}
    report = benchmark_report(pd.Series(dtype=float), combined)
    # Drop the "strategy" row (empty) since we pass a phony strategy series
    report = report.drop("strategy")
    say(report.round(3).to_string())

    say("\nDone.")
    return {
        "ridge_ic": ridge_result.aggregate_ic_mean,
        "ridge_ic_ci": (ic_bs_ridge.ci_low, ic_bs_ridge.ci_high),
        "lgbm_ic": lgbm_result.aggregate_ic_mean,
        "lgbm_ic_ci": (ic_bs_lgbm.ci_low, ic_bs_lgbm.ci_high),
        "ridge_net_sharpe": float(sharpe(ridge_net)),
        "ridge_net_sharpe_ci": (sharpe_bs_ridge.ci_low, sharpe_bs_ridge.ci_high),
        "lgbm_net_sharpe": float(sharpe(lgbm_net)),
        "lgbm_net_sharpe_ci": (sharpe_bs_lgbm.ci_low, sharpe_bs_lgbm.ci_high),
        "ridge_net_mdd": float(max_drawdown(ridge_net)),
        "lgbm_net_mdd": float(max_drawdown(lgbm_net)),
        "ridge_dsr": ridge_dsr,
        "lgbm_dsr": lgbm_dsr,
        "ridge_placebo_percentile": ridge_placebo.percentile,
        "lgbm_placebo_percentile": lgbm_placebo.percentile,
        "ridge_mean_turnover": float(ridge_turn.mean()),
        "lgbm_mean_turnover": float(lgbm_turn.mean()),
        "report": report,
    }


def dates_range_str(dates: pd.DatetimeIndex) -> str:
    return f"{dates.min().date()} → {dates.max().date()}"


if __name__ == "__main__":
    run()
