"""End-to-end smoke test for Phase 0.

Exercises every component: data → universe → signal → validation splits →
cross-sectional evaluation → benchmarks → costs → leakage checks → report.

The signal is deliberately trivial (past 21-day return, cross-sectionally
ranked into a monthly-rebalanced top-decile long portfolio). This is close to
a *short-term-reversal* setup — most of the literature finds this loses money
after costs. So a negative Sharpe here is not evidence of a bug; the point is
wiring, not alpha.

`locked_test` is not read anywhere below. If the audit log shows a
`locked_test_read` entry after running this, something is wrong.

Run with: ``uv run python scripts/smoke_phase0.py``
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import (
    benchmark_report,
    build_suite,
    long_to_wide_close,
)
from src.costs import apply_costs, turnover_from_weights
from src.data.ohlcv import get_ohlcv
from src.leakage import (
    NOISE_COLUMN,
    add_noise_feature,
    assert_feature_lookback,
    assert_noise_not_important,
    shuffle_target,
)
from src.metrics import rank_ic, top_decile_minus_universe
from src.metrics.portfolio import max_drawdown, sharpe, sortino
from src.universe.pit import get_universe
from src.validation.splits import make_split, walk_forward_purged

SIGNAL_LOOKBACK = 21   # trading days (~1 month)
FORWARD_HORIZON = 21
N_FOLDS = 5
TOP_FRAC = 0.1


# ---------- Signal / target ----------------------------------------------


def past_return_signal(prices: pd.DataFrame, lookback: int = SIGNAL_LOOKBACK) -> pd.DataFrame:
    """Wide (date × ticker): past-`lookback` simple return."""
    return prices / prices.shift(lookback) - 1.0


def forward_return_target(prices: pd.DataFrame, horizon: int = FORWARD_HORIZON) -> pd.DataFrame:
    """Wide (date × ticker): forward `horizon`-day simple return."""
    return prices.shift(-horizon) / prices - 1.0


def _wide_to_multi(wide: pd.DataFrame, name: str) -> pd.Series:
    return (
        wide.stack(future_stack=True)
        .rename(name)
        .reorder_levels(["date", "ticker"])
        .sort_index()
    )


# ---------- Portfolio construction ---------------------------------------


def _monthly_top_decile_weights(
    prices: pd.DataFrame, score: pd.DataFrame, top_frac: float
) -> pd.DataFrame:
    """Monthly-rebalanced equal-weight top-`top_frac` weights, daily-indexed."""
    monthly_score = score.groupby(pd.Grouper(freq="ME")).last()

    def _row(row: pd.Series) -> pd.Series:
        valid = row.dropna()
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_frac))
        top = valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[top.index] = 1.0 / len(top)
        return w

    monthly_w = monthly_score.apply(_row, axis=1)
    return monthly_w.reindex(prices.index, method="ffill").shift(1)


# ---------- Main ---------------------------------------------------------


def run(verbose: bool = True) -> dict[str, Any]:
    def say(msg: str = ""):
        if verbose:
            print(msg)

    # ---- Data -----------------------------------------------------------
    tickers = get_universe(date.today())
    start, end = date(2015, 1, 1), date.today()

    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    dates = prices.index

    say("=" * 68)
    say(f"Phase 0 smoke — {len(tickers)} tickers, {len(dates)} trading days")
    say(f"                {dates.min().date()} → {dates.max().date()}")
    say("=" * 68)

    # ---- Leakage checks -------------------------------------------------
    say("\n[1/5] Leakage checks")

    def _signal_fn(p: pd.DataFrame) -> pd.Series:
        return _wide_to_multi(past_return_signal(p), "signal").dropna()

    sample = prices.iloc[:200]
    assert_feature_lookback(_signal_fn, sample, n_samples=8)
    say(f"      ✓ assert_feature_lookback on {SIGNAL_LOOKBACK}-day return: causal")

    # Feature-importance sanity via correlation with target
    signal_long = _wide_to_multi(past_return_signal(prices), "signal").dropna()
    target_long = _wide_to_multi(forward_return_target(prices), "target").dropna()
    aligned = pd.concat([signal_long, target_long], axis=1).dropna()
    feat = add_noise_feature(pd.DataFrame({"signal": aligned["signal"]}), seed=42)
    importances = feat.corrwith(aligned["target"]).abs()
    assert_noise_not_important(importances, top_k=1)
    say(f"      ✓ assert_noise_not_important: {importances.round(4).to_dict()}")

    # Shuffled-target sanity
    real_ic = rank_ic(aligned["signal"], aligned["target"])
    shuffled = shuffle_target(aligned["target"], seed=42, within_date=True)
    shuffled_ic = rank_ic(aligned["signal"], shuffled)
    say(
        f"      ✓ shuffle_target: real IC = {real_ic.mean:+.4f} (t={real_ic.t_stat:+.2f}), "
        f"shuffled IC = {shuffled_ic.mean:+.4f}"
    )
    assert abs(shuffled_ic.mean) < 0.02, f"shuffled IC {shuffled_ic.mean} too large"

    # ---- Split + walk-forward CV ---------------------------------------
    say("\n[2/5] Splits and walk-forward CV")
    split = make_split(dates)
    dev_positions = np.concatenate([split.train, split.val])
    dev_dates = dates[dev_positions]
    say(
        f"      Split: train={len(split.train)} val={len(split.val)} "
        f"wfoos={len(split.wfoos)} locked_test={len(split.locked_test)}"
    )
    say(f"      Locked-test remains SEALED (not read below).")

    folds = walk_forward_purged(
        dev_dates,
        n_folds=N_FOLDS,
        forward_horizon=FORWARD_HORIZON,
        embargo=FORWARD_HORIZON,
        label="phase0_smoke",
    )
    fold_ics: list[float] = []
    for f in folds:
        fold_dates = dev_dates[f.val_idx]
        sub = aligned.loc[aligned.index.get_level_values("date").isin(fold_dates)]
        if len(sub) < 20:
            continue
        r = rank_ic(sub["signal"], sub["target"])
        fold_ics.append(r.mean)
        say(f"      fold {f.fold_id}: n_dates={r.n_dates:>4d}, IC={r.mean:+.4f}, t={r.t_stat:+.2f}")
    ic_mean = float(np.mean(fold_ics)) if fold_ics else float("nan")
    say(f"      mean IC across folds: {ic_mean:+.4f}")

    # ---- Portfolio: monthly top-decile long-only -----------------------
    say("\n[3/5] Portfolio construction")
    signal_wide = past_return_signal(prices)
    weights = _monthly_top_decile_weights(prices, signal_wide, top_frac=TOP_FRAC)
    daily_r = prices.pct_change(fill_method=None)

    gross_returns = (weights * daily_r).sum(axis=1, skipna=True)
    first_active = weights.notna().any(axis=1).idxmax() if weights.notna().any().any() else None
    if first_active is not None:
        gross_returns = gross_returns.loc[gross_returns.index >= first_active]

    turnover = turnover_from_weights(weights.dropna(how="all"))
    turnover = turnover.reindex(gross_returns.index).fillna(0.0)
    net_returns = apply_costs(gross_returns, turnover)

    # Restrict to dev window (do NOT include wfoos or locked_test).
    dev_mask = gross_returns.index.isin(dev_dates)
    gross_dev = gross_returns.loc[dev_mask]
    net_dev = net_returns.loc[dev_mask]

    top_dec = top_decile_minus_universe(aligned["signal"], aligned["target"])
    say(f"      top_decile_minus_universe: {top_dec:+.5f}")
    say(f"      dev-window returns: {len(gross_dev)} days, mean turnover = {turnover.mean():.3f}")
    say(
        f"      gross:  Sharpe={sharpe(gross_dev):+.2f}  Sortino={sortino(gross_dev):+.2f}  "
        f"MDD={max_drawdown(gross_dev):.2%}"
    )
    say(
        f"      net:    Sharpe={sharpe(net_dev):+.2f}  Sortino={sortino(net_dev):+.2f}  "
        f"MDD={max_drawdown(net_dev):.2%}"
    )

    # ---- Benchmarks + report -------------------------------------------
    say("\n[4/5] Benchmark comparison (over dev window)")
    suite = build_suite(tickers, start, end)
    benchmarks_dev = {name: s.loc[s.index.isin(dev_dates)] for name, s in suite.items()}

    report = benchmark_report(net_dev, benchmarks_dev)
    say(report.round(3).to_string())

    # ---- Return everything for the pytest assertion --------------------
    say("\n[5/5] Done.")
    return {
        "n_days": len(dates),
        "n_dev_days": len(gross_dev),
        "n_folds_evaluated": len(fold_ics),
        "ic_mean": ic_mean,
        "gross_sharpe": sharpe(gross_dev),
        "net_sharpe": sharpe(net_dev),
        "gross_mdd": max_drawdown(gross_dev),
        "net_mdd": max_drawdown(net_dev),
        "mean_turnover": float(turnover.mean()),
        "top_decile_minus_universe": top_dec,
        "shuffled_ic": shuffled_ic.mean,
        "real_ic": real_ic.mean,
        "report": report,
    }


if __name__ == "__main__":
    run()
