"""Decile analysis of `momentum_12_1` against forward 20-day excess return.

Investigates the Phase 2.C paradox: pooled rank IC of momentum_12_1 vs the
h=20 target is negative (−0.015, t=−2.9), yet the long-top-decile momentum
benchmark portfolio achieves Sharpe 0.96. If the payoff is concentrated
non-linearly in the top decile, standard rank IC (which measures pooled
monotonicity) can look bad even when the head of the distribution is
profitable.

Output:
- Full-window per-decile mean forward excess return with 95% block-
  bootstrap CIs.
- Per-year table so we can see which regimes drove the aggregate result.
- Interpretation printed to stdout and written to
  docs/phase3_momentum_decile.md.

`locked_test` is not read.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks.suite import long_to_wide_close
from src.data.ohlcv import get_ohlcv
from src.features.targets import forward_excess_return, pit_membership_matrix
from src.metrics.bootstrap import block_bootstrap_scalar
from src.universe.pit import universe_union
from src.validation.splits import make_split

N_DECILES = 10
FORWARD_HORIZON = 20


def momentum_12_1_signal(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices.shift(21) / prices.shift(252))


def _decile_returns_per_date(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    pit_mask: pd.DataFrame,
    n_deciles: int,
) -> pd.DataFrame:
    """For each date, bucket tickers by signal decile, compute mean target per bucket."""
    common_dates = signal.index.intersection(target.index).intersection(pit_mask.index)
    rows = {}
    for d in common_dates:
        sig = signal.loc[d]
        tgt = target.loc[d]
        pit = pit_mask.loc[d]
        valid = pit & sig.notna() & tgt.notna()
        if valid.sum() < 2 * n_deciles:
            continue
        sig_v = sig[valid]
        tgt_v = tgt[valid]
        ranks = sig_v.rank(pct=True)
        buckets = np.ceil(ranks * n_deciles).clip(1, n_deciles).astype(int)
        rows[d] = tgt_v.groupby(buckets).mean()
    df = pd.DataFrame(rows).T
    df.columns = [f"D{c}" for c in df.columns]
    return df.sort_index()


def _aggregate_deciles(
    per_date: pd.DataFrame, n_iters: int = 2000, block_len: int = 5
) -> pd.DataFrame:
    stats = {}
    for col in per_date.columns:
        s = per_date[col].dropna().to_numpy()
        if len(s) < 10:
            stats[col] = {"mean": float("nan"), "ci_low": float("nan"),
                          "ci_high": float("nan"), "t_stat": float("nan"), "n": len(s)}
            continue
        r = block_bootstrap_scalar(s, np.mean, n_iters=n_iters, block_len=block_len)
        t_stat = r.mean / r.se if r.se > 0 else float("nan")
        stats[col] = {"mean": r.mean, "ci_low": r.ci_low, "ci_high": r.ci_high,
                      "t_stat": t_stat, "n": len(s)}
    return pd.DataFrame(stats).T


def run() -> dict:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)

    split = make_split(prices.index)
    dev_dates = prices.index[np.concatenate([split.train, split.val])]

    signal = momentum_12_1_signal(prices)
    pit = pit_membership_matrix(prices.index, list(prices.columns))
    target = forward_excess_return(prices, horizon=FORWARD_HORIZON, pit_membership=pit)

    signal_dev = signal.loc[dev_dates]
    target_dev = target.loc[dev_dates]
    pit_dev = pit.loc[dev_dates]

    print("=" * 78)
    print("Momentum 12-1 decile forward-return analysis")
    print(f"  Dev window: {dev_dates.min().date()} → {dev_dates.max().date()}")
    print(f"  Signal: log(P_{{t-21}} / P_{{t-252}})")
    print(f"  Target: forward {FORWARD_HORIZON}-day excess return vs PIT universe mean")
    print("=" * 78)

    print("\nComputing per-date deciles ...")
    per_date = _decile_returns_per_date(signal_dev, target_dev, pit_dev, N_DECILES)
    print(f"  {len(per_date)} dates with valid data")

    print("\nAggregate decile forward return (mean + 95% block-bootstrap CI):")
    agg = _aggregate_deciles(per_date)
    print(agg.round(6).to_string())

    d10 = agg.loc["D10"]
    d1 = agg.loc["D1"]
    top_minus_bot = d10["mean"] - d1["mean"]
    print(f"\nD10 - D1 (long top-decile momentum minus short bottom): {top_minus_bot:+.5f}")
    print(f"D10:  {d10['mean']:+.5f}  [{d10['ci_low']:+.5f}, {d10['ci_high']:+.5f}]  t={d10['t_stat']:+.2f}")
    print(f"D1:   {d1['mean']:+.5f}  [{d1['ci_low']:+.5f}, {d1['ci_high']:+.5f}]  t={d1['t_stat']:+.2f}")

    per_date_reset = per_date.copy()
    per_date_reset["year"] = per_date_reset.index.year
    year_stats = per_date_reset.groupby("year").mean()
    print("\nMean decile returns by year (rough — no CIs):")
    print(year_stats.round(5).to_string())

    payload = {
        "dev_start": str(dev_dates.min().date()),
        "dev_end": str(dev_dates.max().date()),
        "aggregate": {c: agg.loc[c].to_dict() for c in agg.index},
        "by_year": {int(y): year_stats.loc[y].to_dict() for y in year_stats.index},
        "d10_minus_d1_mean": float(top_minus_bot),
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase3_momentum_decile.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nResults saved to {out_path.name}")

    return payload


if __name__ == "__main__":
    run()
