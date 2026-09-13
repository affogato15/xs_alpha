from datetime import date

import pandas as pd
import pytest

from src.universe.pit import get_universe


def _membership(rows: list[tuple[str, str | None, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ticker", "in_date", "out_date"]).fillna("")


# ---- CSV-backed prototype -------------------------------------------------


def test_csv_universe_is_deterministic():
    a = get_universe(date(2024, 1, 1))
    b = get_universe(date(2024, 1, 1))
    assert a == b
    assert len(a) > 0
    assert a == sorted(a)


def test_csv_universe_prototype_is_time_invariant():
    """Current CSV has no in_date/out_date, so every date returns the same set.

    Once real PIT membership is wired, this test is expected to fail and be
    replaced by an era-specific set of assertions.
    """
    assert get_universe(date(2010, 1, 1)) == get_universe(date(2024, 1, 1))


# ---- PIT gating logic (synthetic, exercises the future contract) ---------


def test_in_date_excludes_pre_ipo():
    m = _membership([("NEWCO", "2020-01-01", None), ("OLD", None, None)])
    assert get_universe(date(2019, 12, 31), membership=m) == ["OLD"]
    assert get_universe(date(2020, 1, 1), membership=m) == ["NEWCO", "OLD"]


def test_out_date_excludes_post_delisting():
    m = _membership([("GONE", None, "2022-06-30"), ("STAYS", None, None)])
    assert get_universe(date(2022, 6, 30), membership=m) == ["GONE", "STAYS"]
    assert get_universe(date(2022, 7, 1), membership=m) == ["STAYS"]


def test_no_silent_drops_between_dates():
    """Contract: a ticker present at `d1` and absent at `d2 > d1` must have an
    `out_date` in `(d1, d2]`. If not, the CSV lost it silently, which we forbid."""
    m = _membership(
        [
            ("A", None, "2021-06-30"),
            ("B", "2022-01-01", None),
            ("C", None, None),
        ]
    )
    d1 = date(2021, 1, 1)
    d2 = date(2023, 1, 1)
    u1 = set(get_universe(d1, membership=m))
    u2 = set(get_universe(d2, membership=m))
    dropped = u1 - u2
    for t in dropped:
        out = m.loc[m["ticker"] == t, "out_date"].iloc[0]
        assert out, f"{t} dropped between {d1} and {d2} with no out_date"
        assert d1 < pd.Timestamp(out).date() <= d2, (
            f"{t} dropped but out_date {out} is outside ({d1}, {d2}]"
        )


def test_membership_missing_column_raises():
    bad = pd.DataFrame({"ticker": ["A"], "in_date": [""]})  # no out_date
    with pytest.raises(ValueError, match="missing"):
        get_universe(date(2024, 1, 1), membership=bad)


def test_membership_duplicate_ticker_raises():
    bad = _membership([("A", None, None), ("A", "2020-01-01", None)])
    with pytest.raises(ValueError, match="duplicate"):
        get_universe(date(2024, 1, 1), membership=bad)
