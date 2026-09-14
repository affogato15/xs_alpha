"""Point-in-time universe membership.

The public interface is `get_universe(as_of) -> list[str]`. The current
implementation reads `configs/universe.csv`, which is a flat placeholder list
with empty `in_date`/`out_date` columns — so every date returns the same set.

The PIT gating logic (only include a ticker if `in_date <= as_of <= out_date`)
is already wired here. When Phase 1 ships a real membership table, only the
CSV changes; downstream code does not.

Injecting a `membership` DataFrame lets tests exercise the PIT gate on
synthetic data without touching the on-disk config.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Iterable

import pandas as pd

from src.settings import CONFIGS_DIR

UNIVERSE_CSV = CONFIGS_DIR / "universe.csv"
MEMBERSHIP_COLUMNS = ["ticker", "in_date", "out_date"]


@lru_cache(maxsize=1)
def _load_membership_from_csv() -> pd.DataFrame:
    df = pd.read_csv(
        UNIVERSE_CSV,
        comment="#",
        dtype={"ticker": str, "in_date": str, "out_date": str},
        keep_default_na=False,
    )
    return _normalise_membership(df)


def _normalise_membership(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MEMBERSHIP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"membership table missing columns: {missing}")
    out = df[MEMBERSHIP_COLUMNS].copy()
    out["ticker"] = out["ticker"].str.strip()
    out["in_date"] = pd.to_datetime(out["in_date"].replace("", pd.NA), errors="coerce")
    out["out_date"] = pd.to_datetime(out["out_date"].replace("", pd.NA), errors="coerce")
    _assert_no_overlapping_intervals(out)
    return out


def _assert_no_overlapping_intervals(df: pd.DataFrame) -> None:
    """Multiple rows per ticker are allowed (re-entries), but their
    [in_date, out_date] ranges must not overlap."""
    for ticker, group in df.groupby("ticker"):
        if len(group) < 2:
            continue
        sorted_g = group.sort_values("in_date", na_position="first")
        for prev, curr in zip(sorted_g.itertuples(), sorted_g.iloc[1:].itertuples()):
            prev_out = prev.out_date
            curr_in = curr.in_date
            if pd.isna(prev_out):
                raise ValueError(
                    f"ticker {ticker!r}: earlier row has open out_date but a later row exists"
                )
            if not pd.isna(curr_in) and curr_in <= prev_out:
                raise ValueError(
                    f"ticker {ticker!r}: overlapping intervals "
                    f"(prev out_date={prev_out.date()}, next in_date={curr_in.date()})"
                )


def universe_union(window_start: date, window_end: date) -> list[str]:
    """Sorted union of tickers active at any point in ``[window_start, window_end]``.

    Useful when a caller (backtest, warmup script) needs the *pool of all names
    that ever appear in the universe during the window*, as opposed to
    ``get_universe(as_of)`` which returns only names active on a specific date.
    """
    df = _load_membership_from_csv()
    ws = pd.Timestamp(window_start)
    we = pd.Timestamp(window_end)
    in_lower = df["in_date"].fillna(pd.Timestamp("1900-01-01"))
    out_upper = df["out_date"].fillna(pd.Timestamp("2100-01-01"))
    active_at_any_point = (in_lower <= we) & (out_upper >= ws)
    return sorted(df.loc[active_at_any_point, "ticker"].unique().tolist())


def get_universe(
    as_of: date,
    *,
    membership: pd.DataFrame | None = None,
    liquid_tickers: Iterable[str] | None = None,
) -> list[str]:
    """Return the sorted list of tickers investable at `as_of`.

    A ticker with multiple rows (re-entered the index) is returned if *any*
    of its intervals contains `as_of`. Returned list is de-duplicated.

    `liquid_tickers`, if provided, intersects PIT membership with a caller-
    supplied liquidity screen. Typically produced via
    `src.universe.liquidity.liquid_tickers_at(mask, as_of)`.
    """
    df = _load_membership_from_csv() if membership is None else _normalise_membership(membership)
    ts = pd.Timestamp(as_of)
    active = (df["in_date"].isna() | (df["in_date"] <= ts)) & (
        df["out_date"].isna() | (df["out_date"] >= ts)
    )
    tickers = df.loc[active, "ticker"].unique().tolist()
    if liquid_tickers is not None:
        allowed = set(liquid_tickers)
        tickers = [t for t in tickers if t in allowed]
    return sorted(tickers)
