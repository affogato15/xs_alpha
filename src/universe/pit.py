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
    if out["ticker"].duplicated().any():
        dups = out.loc[out["ticker"].duplicated(), "ticker"].tolist()
        raise ValueError(f"duplicate tickers in membership table: {dups}")
    return out


def get_universe(
    as_of: date, *, membership: pd.DataFrame | None = None
) -> list[str]:
    """Return the sorted list of tickers investable at `as_of`."""
    df = _load_membership_from_csv() if membership is None else _normalise_membership(membership)
    ts = pd.Timestamp(as_of)
    active = (df["in_date"].isna() | (df["in_date"] <= ts)) & (
        df["out_date"].isna() | (df["out_date"] >= ts)
    )
    return sorted(df.loc[active, "ticker"].tolist())
