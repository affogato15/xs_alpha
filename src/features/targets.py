"""Forward excess-return targets for the cross-sectional model.

The target is the forward `h`-day simple return of a name minus the
contemporaneous equal-weighted forward return of the *PIT-active universe
on the same signal date*. Formally, for a signal date `t` and horizon `h`:

    R_{i, t → t+h}  = prices[t+h, i] / prices[t, i] - 1
    R_{u, t → t+h}  = mean_{j ∈ PIT_universe(t)} R_{j, t → t+h}
    y_{i, t}        = R_{i, t → t+h} - R_{u, t → t+h}   if i ∈ PIT_universe(t)
                    = NaN                                otherwise

Additional guard: if fewer than `min_universe_size` members of PIT_universe(t)
have a finite forward return, the benchmark is deemed unstable and *every*
target on date `t` is set to NaN.

By construction, the per-date cross-sectional mean of `y_{i, t}` across
`PIT_universe(t)` is zero.

These are deliberately forward-looking outputs. `assert_feature_lookback`
run against `forward_excess_return` **must fail** — that failure is a
positive confirmation that the audit tool catches non-causal computations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.settings import BASE_DIR

DEFAULT_HORIZONS = [1, 5, 10, 20, 40, 60, 120]
DEFAULT_MIN_UNIVERSE_SIZE = 10
TARGETS_DIR = BASE_DIR / "data" / "features"

# Target horizon (trading days) used by Phase 2 model training.
#
# Chosen from the signal-decay analysis in `scripts/signal_decay.py` and
# documented in `docs/phase2_signal_decay.md`. h=20 sits at a practical
# operating point: reversal-signal IC is +0.019 (t=+5.10) — same order of
# magnitude as the h=40 peak of +0.022 (t=+6.23) but with more non-
# overlapping validation blocks and one calendar-month rebalance
# convention that maps cleanly to standard cross-sectional literature.
TARGET_HORIZON = 20
assert TARGET_HORIZON in DEFAULT_HORIZONS


def pit_membership_matrix(
    dates: pd.DatetimeIndex, tickers: list[str]
) -> pd.DataFrame:
    """Boolean (date × ticker) mask from configs/universe.csv.

    True iff the ticker is a PIT member on the date. Multiple rows per
    ticker (re-entries) are unioned into a single membership series.
    """
    from src.universe.pit import _load_membership_from_csv

    mat = pd.DataFrame(False, index=dates, columns=tickers)
    df = _load_membership_from_csv()
    ticker_set = set(tickers)
    date_min, date_max = dates.min(), dates.max()

    for row in df.itertuples(index=False):
        if row.ticker not in ticker_set:
            continue
        in_d = row.in_date if pd.notna(row.in_date) else date_min
        out_d = row.out_date if pd.notna(row.out_date) else date_max
        mask = (dates >= in_d) & (dates <= out_d)
        mat.loc[mask, row.ticker] = True

    return mat


def forward_excess_return(
    prices: pd.DataFrame,
    horizon: int,
    pit_membership: pd.DataFrame | None = None,
    min_universe_size: int = DEFAULT_MIN_UNIVERSE_SIZE,
) -> pd.DataFrame:
    """Wide (date × ticker) DataFrame of forward-`horizon` excess returns.

    See module docstring for the definition and the PIT/coverage rules.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    forward = prices.shift(-horizon) / prices - 1.0

    if pit_membership is None:
        # Treat every column with data as a member — useful in tests, and
        # equivalent to "no external universe filter".
        member_mask = forward.notna()
    else:
        pit_membership = pit_membership.reindex(index=prices.index, columns=prices.columns).fillna(False)
        member_mask = pit_membership & forward.notna()

    n_members = member_mask.sum(axis=1)
    valid_dates = n_members >= min_universe_size

    benchmark = forward.where(member_mask).mean(axis=1, skipna=True)
    benchmark = benchmark.where(valid_dates)

    target = forward.sub(benchmark, axis=0)
    target = target.where(member_mask & valid_dates.to_numpy()[:, None])
    return target


def build_targets(
    prices: pd.DataFrame,
    horizons: list[int] = None,
    pit_membership: pd.DataFrame | None = None,
    min_universe_size: int = DEFAULT_MIN_UNIVERSE_SIZE,
) -> pd.DataFrame:
    """Long-format `(date, ticker) → target_h{H}` DataFrame across horizons.

    If `pit_membership` is None it is built automatically from
    `configs/universe.csv` via `pit_membership_matrix`.
    """
    if horizons is None:
        horizons = list(DEFAULT_HORIZONS)
    if pit_membership is None:
        pit_membership = pit_membership_matrix(
            prices.index, list(prices.columns)
        )

    frames = []
    for h in horizons:
        wide = forward_excess_return(
            prices, h, pit_membership=pit_membership, min_universe_size=min_universe_size
        )
        frames.append(wide.stack(future_stack=True).rename(f"target_h{h}"))

    out = pd.concat(frames, axis=1)
    out.index = out.index.set_names(["date", "ticker"])
    return out.sort_index()


def target_spec_hash(
    horizons: list[int] = None,
    min_universe_size: int = DEFAULT_MIN_UNIVERSE_SIZE,
) -> str:
    if horizons is None:
        horizons = list(DEFAULT_HORIZONS)
    payload = json.dumps(
        {"horizons": sorted(horizons), "min_universe_size": min_universe_size},
        sort_keys=True,
    ).encode()
    return hashlib.sha1(payload).hexdigest()[:8]


def cached_targets_path(horizons=None, min_universe_size=DEFAULT_MIN_UNIVERSE_SIZE) -> Path:
    return TARGETS_DIR / f"targets_{target_spec_hash(horizons, min_universe_size)}.parquet"


def load_or_build_targets(
    prices: pd.DataFrame,
    horizons: list[int] = None,
    pit_membership: pd.DataFrame | None = None,
    min_universe_size: int = DEFAULT_MIN_UNIVERSE_SIZE,
    *,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    path = cached_targets_path(horizons, min_universe_size)
    if path.exists() and not force_rebuild:
        return pd.read_parquet(path)
    targets = build_targets(prices, horizons, pit_membership, min_universe_size)
    TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    targets.to_parquet(path)
    return targets
