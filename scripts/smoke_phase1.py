"""End-to-end smoke test with PIT-aware universe restriction at each rebalance.

Structure is identical to `scripts/smoke_phase0.py`. Two differences:

1. The ticker pool is the **union** of names that appeared anywhere in the
   S&P 500 during the study window (~770 tickers), not the today-snapshot
   of current members. This includes names that were later removed and
   excludes forward-looking bias from names added after 2015.

2. Portfolio weights at each month-end are formed only from the tickers
   that were actually in the S&P 500 on that rebalance date, per
   `get_universe(as_of)`. IC computation is likewise restricted per-date.

Together these eliminate the two remaining survivorship-bias surfaces in
the Phase 0 smoke: forward-looking membership and missing exited names.

`smoke_phase0.py` remains frozen so the two scripts' outputs can be
compared. See `docs/phase1_results.md`.

Run with: ``uv run python scripts/smoke_phase1.py``
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.benchmarks import benchmark_report, build_suite, long_to_wide_close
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
from src.universe.pit import get_universe, universe_union
from src.validation.splits import make_split, walk_forward_purged

SIGNAL_LOOKBACK = 21
FORWARD_HORIZON = 21
N_FOLDS = 5
TOP_FRAC = 0.1


def past_return_signal(prices: pd.DataFrame, lookback: int = SIGNAL_LOOKBACK) -> pd.DataFrame:
    return prices / prices.shift(lookback) - 1.0


def forward_return_target(prices: pd.DataFrame, horizon: int = FORWARD_HORIZON) -> pd.DataFrame:
    return prices.shift(-horizon) / prices - 1.0


def _wide_to_multi(wide: pd.DataFrame, name: str) -> pd.Series:
    return (
        wide.stack(future_stack=True)
        .rename(name)
        .reorder_levels(["date", "ticker"])
        .sort_index()
    )


def _pit_restrict(aligned: pd.DataFrame) -> pd.DataFrame:
    """Keep only (date, ticker) rows where the ticker was a PIT member on the date."""
    dates = aligned.index.get_level_values("date").unique()
    per_date_members = {d: set(get_universe(d.date())) for d in dates}
    tickers = aligned.index.get_level_values("ticker")
    date_vals = aligned.index.get_level_values("date")
    mask = np.array([t in per_date_members[d] for t, d in zip(tickers, date_vals)])
    return aligned.loc[mask]


def _monthly_top_decile_weights_pit(
    prices: pd.DataFrame, score: pd.DataFrame, top_frac: float
) -> pd.DataFrame:
    """Monthly rebalance; pool at each month-end restricted to PIT membership."""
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


def run(verbose: bool = True) -> dict[str, Any]:
    def say(msg: str = "") -> None:
        if verbose:
            print(msg)

    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)

    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    dates = prices.index

    say("=" * 68)
    say(f"Phase 1 smoke — {len(tickers)} ticker union across window, PIT-restricted per date")
    say(f"                {len(prices.columns)} tickers with data, {len(dates)} trading days")
    say(f"                {dates.min().date()} → {dates.max().date()}")
    say("=" * 68)

    # ---- Leakage checks ------------------------------------------------
    say("\n[1/5] Leakage checks")

    def _signal_fn(p: pd.DataFrame) -> pd.Series:
        return _wide_to_multi(past_return_signal(p), "signal").dropna()

    sample = prices.iloc[:200]
    assert_feature_lookback(_signal_fn, sample, n_samples=8)
    say(f"      ✓ assert_feature_lookback on {SIGNAL_LOOKBACK}-day return: causal")

    signal_long = _wide_to_multi(past_return_signal(prices), "signal").dropna()
    target_long = _wide_to_multi(forward_return_target(prices), "target").dropna()
    aligned = pd.concat([signal_long, target_long], axis=1).dropna()
    aligned = _pit_restrict(aligned)
    say(f"      PIT-restricted aligned pairs: {len(aligned):,} (from {len(signal_long):,})")

    feat = add_noise_feature(pd.DataFrame({"signal": aligned["signal"]}), seed=42)
    importances = feat.corrwith(aligned["target"]).abs()
    assert_noise_not_important(importances, top_k=1)
    say(f"      ✓ assert_noise_not_important: {importances.round(4).to_dict()}")

    real_ic = rank_ic(aligned["signal"], aligned["target"])
    shuffled = shuffle_target(aligned["target"], seed=42, within_date=True)
    shuffled_ic = rank_ic(aligned["signal"], shuffled)
    say(
        f"      ✓ shuffle_target: real IC = {real_ic.mean:+.4f} (t={real_ic.t_stat:+.2f}), "
        f"shuffled IC = {shuffled_ic.mean:+.4f}"
    )
    assert abs(shuffled_ic.mean) < 0.02

    # ---- Split + walk-forward CV --------------------------------------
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
        label="phase1_smoke",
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

    # ---- Portfolio: PIT-aware monthly top-decile long-only ------------
    say("\n[3/5] Portfolio construction (PIT-restricted at each rebalance)")
    signal_wide = past_return_signal(prices)
    weights = _monthly_top_decile_weights_pit(prices, signal_wide, top_frac=TOP_FRAC)
    daily_r = prices.pct_change(fill_method=None)

    gross_returns = (weights * daily_r).sum(axis=1, skipna=True)
    first_active = weights.notna().any(axis=1).idxmax() if weights.notna().any().any() else None
    if first_active is not None:
        gross_returns = gross_returns.loc[gross_returns.index >= first_active]

    turnover = turnover_from_weights(weights.dropna(how="all"))
    turnover = turnover.reindex(gross_returns.index).fillna(0.0)
    net_returns = apply_costs(gross_returns, turnover)

    dev_mask = gross_returns.index.isin(dev_dates)
    gross_dev = gross_returns.loc[dev_mask]
    net_dev = net_returns.loc[dev_mask]

    top_dec = top_decile_minus_universe(aligned["signal"], aligned["target"])
    say(f"      top_decile_minus_universe (PIT-restricted): {top_dec:+.5f}")
    say(f"      dev-window returns: {len(gross_dev)} days, mean turnover = {turnover.mean():.3f}")
    say(
        f"      gross:  Sharpe={sharpe(gross_dev):+.2f}  Sortino={sortino(gross_dev):+.2f}  "
        f"MDD={max_drawdown(gross_dev):.2%}"
    )
    say(
        f"      net:    Sharpe={sharpe(net_dev):+.2f}  Sortino={sortino(net_dev):+.2f}  "
        f"MDD={max_drawdown(net_dev):.2%}"
    )

    # ---- Benchmarks ---------------------------------------------------
    say("\n[4/5] Benchmark comparison (over dev window)")
    # Benchmarks use the current-snapshot universe as in Phase 0 — proper PIT
    # for benchmark portfolios is a bigger refactor (out of scope for smoke).
    snapshot_tickers = get_universe(date.today())
    suite = build_suite(snapshot_tickers, start, end)
    benchmarks_dev = {name: s.loc[s.index.isin(dev_dates)] for name, s in suite.items()}

    report = benchmark_report(net_dev, benchmarks_dev)
    say(report.round(3).to_string())

    say("\n[5/5] Done.")
    return {
        "n_universe_union": len(tickers),
        "n_with_data": int(prices.columns.size),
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
