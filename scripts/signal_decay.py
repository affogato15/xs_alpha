"""Signal decay analysis: cross-sectional rank IC as a function of forward horizon.

For each of three naive causal signals and each candidate horizon in
{1, 5, 10, 20, 40, 60, 120}, computes Spearman rank IC over the train ∪ val
dev window. The peak of the IC curve determines TARGET_HORIZON that
Phase 2.D/E use for model training.

Signals:
- ``-1 * past_21d_return``  — flipped short-term momentum, i.e. a
  reversal bet (Jegadeesh 1990).
- ``momentum_12_1``          — log(P_{t-21} / P_{t-252}), the classic
  12-1 momentum (Jegadeesh & Titman 1993).
- ``-1 * realized_vol_20``   — negated 20-day realized volatility, i.e. a
  low-vol bet (Frazzini & Pedersen 2014).

Only ``train ∪ val`` dates are used; ``wfoos`` and ``locked_test`` blocks
are untouched. Every walk-forward call would land in the audit log, but
this script computes IC directly without a fold structure, so no audit
entry is written.

Usage: ``uv run python scripts/signal_decay.py``
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.benchmarks.suite import long_to_wide_close
from src.data.ohlcv import get_ohlcv
from src.features.targets import build_targets, pit_membership_matrix
from src.metrics.cross_section import rank_ic
from src.universe.pit import universe_union
from src.validation.splits import make_split

HORIZONS = [1, 5, 10, 20, 40, 60, 120]


def _short_term_reversal(prices: pd.DataFrame) -> pd.DataFrame:
    return -np.log(prices / prices.shift(21))


def _momentum_12_1(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices.shift(21) / prices.shift(252))


def _low_vol(prices: pd.DataFrame) -> pd.DataFrame:
    daily_log_r = np.log(prices / prices.shift(1))
    return -daily_log_r.rolling(20).std() * np.sqrt(252)


SIGNALS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "-1 * past_21d_return": _short_term_reversal,
    "momentum_12_1":         _momentum_12_1,
    "-1 * realized_vol_20":  _low_vol,
}


def _wide_to_long(wide: pd.DataFrame, name: str, dev_dates: pd.DatetimeIndex) -> pd.Series:
    s = wide.stack(future_stack=True).rename(name).sort_index()
    s.index = s.index.set_names(["date", "ticker"])
    return s.loc[s.index.get_level_values("date").isin(dev_dates)]


def run() -> dict:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)

    split = make_split(prices.index)
    dev_positions = np.concatenate([split.train, split.val])
    dev_dates = prices.index[dev_positions]

    pit = pit_membership_matrix(prices.index, list(prices.columns))

    print("=" * 78)
    print(f"Signal decay analysis on train ∪ val window")
    print(f"  {len(dev_dates)} trading days, {len(tickers)} tickers in universe union")
    print("=" * 78)

    print(f"\nBuilding targets for horizons {HORIZONS} ...")
    targets = build_targets(prices, horizons=HORIZONS, pit_membership=pit)
    dev_mask = targets.index.get_level_values("date").isin(dev_dates)
    targets = targets.loc[dev_mask]

    results = {}
    for sig_name, sig_fn in SIGNALS.items():
        sig_wide = sig_fn(prices)
        sig_long = _wide_to_long(sig_wide, "signal", dev_dates)
        row_mean = {}
        row_tstat = {}
        row_n = {}
        for h in HORIZONS:
            tgt = targets[f"target_h{h}"]
            joined = pd.concat({"signal": sig_long, "target": tgt}, axis=1).dropna()
            if len(joined) < 100:
                row_mean[h] = float("nan")
                row_tstat[h] = float("nan")
                row_n[h] = 0
                continue
            r = rank_ic(joined["signal"], joined["target"])
            row_mean[h] = r.mean
            row_tstat[h] = r.t_stat
            row_n[h] = r.n_dates
        results[sig_name] = {"mean": row_mean, "t_stat": row_tstat, "n_dates": row_n}

    _print_table("Mean rank IC", results, "mean", fmt="+.4f")
    _print_table("t-stat",       results, "t_stat", fmt="+.2f")

    # Suggest TARGET_HORIZON: pick the h that maximises the *sum of absolute IC
    # across the three signals*, restricted to h ≤ 60 (holding period sanity).
    abs_by_h = {}
    for h in HORIZONS:
        if h > 60:
            continue
        s = sum(abs(results[name]["mean"][h]) for name in SIGNALS)
        abs_by_h[h] = s
    suggested = max(abs_by_h, key=abs_by_h.get)
    print(f"\nSuggested TARGET_HORIZON (peak of |IC| sum for h≤60): h = {suggested}")

    # Persist JSON so docs/phase2_signal_decay.md can be regenerated
    out_json = {
        "horizons": HORIZONS,
        "signals": list(SIGNALS.keys()),
        "results": {
            name: {
                "mean": {str(k): v for k, v in inner["mean"].items()},
                "t_stat": {str(k): v for k, v in inner["t_stat"].items()},
                "n_dates": {str(k): v for k, v in inner["n_dates"].items()},
            }
            for name, inner in results.items()
        },
        "suggested_target_horizon": suggested,
        "generated_on": date.today().isoformat(),
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase2_signal_decay.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"Results written to {out_path.relative_to(out_path.parents[1])}")

    return out_json


def _print_table(title: str, results: dict, key: str, fmt: str) -> None:
    print(f"\n{title}:")
    header = f"{'Signal':<24s}"
    for h in HORIZONS:
        header += f"  h={h:>3d}"
    print(header)
    for name, inner in results.items():
        row = f"{name:<24s}"
        for h in HORIZONS:
            v = inner[key][h]
            if np.isnan(v):
                row += f"    NaN "
            else:
                row += f"  {v:{fmt}}"
        print(row)


if __name__ == "__main__":
    run()
