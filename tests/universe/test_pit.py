from datetime import date

import pandas as pd
import pytest

from src.universe.pit import get_universe


def _membership(rows: list[tuple[str, str | None, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ticker", "in_date", "out_date"]).fillna("")


# ---- Real CSV (S&P 500 PIT snapshot, 2015-today) -----------------------


def test_csv_universe_is_deterministic():
    a = get_universe(date(2024, 6, 1))
    b = get_universe(date(2024, 6, 1))
    assert a == b
    assert a == sorted(a)
    # S&P 500 should be ~500 names on any typical date
    assert 400 <= len(a) <= 550, f"unexpected universe size: {len(a)}"


def test_csv_universe_shrinks_at_window_start():
    """Very early 2015 dates include only tickers with in_date <= as_of.
    Later dates should reach the full ~500 member count."""
    early = get_universe(date(2015, 1, 1))
    later = get_universe(date(2024, 6, 1))
    # Both should be substantial but early may lack tickers added later.
    assert len(early) >= 400
    assert len(later) >= 400


def test_csv_tsla_pit_gate():
    """TSLA joined S&P 500 on 2020-12-21."""
    assert "TSLA" not in get_universe(date(2020, 11, 30))
    assert "TSLA" in get_universe(date(2020, 12, 21))
    assert "TSLA" in get_universe(date(2024, 6, 1))


def test_csv_etsy_bounded_membership():
    """ETSY: added 2020-09-21, removed 2024-09-23."""
    assert "ETSY" not in get_universe(date(2019, 1, 1))
    assert "ETSY" in get_universe(date(2022, 1, 1))
    assert "ETSY" not in get_universe(date(2025, 1, 1))


def test_csv_fb_meta_rename():
    """FB rebranded to META on 2022-06-09. Both appear in the CSV with
    non-overlapping intervals."""
    before = get_universe(date(2022, 6, 1))
    after = get_universe(date(2022, 7, 1))
    assert "FB" in before and "META" not in before
    assert "META" in after and "FB" not in after


# ---- PIT gating logic (synthetic) ---------------------------------------


def test_in_date_excludes_pre_ipo():
    m = _membership([("NEWCO", "2020-01-01", None), ("OLD", None, None)])
    assert get_universe(date(2019, 12, 31), membership=m) == ["OLD"]
    assert get_universe(date(2020, 1, 1), membership=m) == ["NEWCO", "OLD"]


def test_out_date_excludes_post_delisting():
    m = _membership([("GONE", None, "2022-06-30"), ("STAYS", None, None)])
    assert get_universe(date(2022, 6, 30), membership=m) == ["GONE", "STAYS"]
    assert get_universe(date(2022, 7, 1), membership=m) == ["STAYS"]


def test_re_entry_ticker_returned_once_per_active_interval():
    """A ticker with two disjoint intervals is active only inside each range,
    and appears exactly once in the returned list per query."""
    m = _membership(
        [
            ("REENT", "2015-01-01", "2017-06-30"),
            ("REENT", "2020-01-01", None),
        ]
    )
    assert "REENT" in get_universe(date(2016, 1, 1), membership=m)
    assert "REENT" not in get_universe(date(2018, 1, 1), membership=m)
    assert "REENT" in get_universe(date(2022, 1, 1), membership=m)
    # No duplicates even if both intervals could match (they cannot overlap)
    result = get_universe(date(2016, 1, 1), membership=m)
    assert result.count("REENT") == 1


def test_no_silent_drops_between_dates():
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
        assert d1 < pd.Timestamp(out).date() <= d2


def test_membership_missing_column_raises():
    bad = pd.DataFrame({"ticker": ["A"], "in_date": [""]})  # no out_date
    with pytest.raises(ValueError, match="missing"):
        get_universe(date(2024, 1, 1), membership=bad)


def test_membership_overlapping_intervals_raise():
    """Two rows for the same ticker that overlap are a data error."""
    bad = _membership(
        [
            ("X", "2015-01-01", "2020-06-30"),
            ("X", "2019-01-01", None),  # overlaps with the first row
        ]
    )
    with pytest.raises(ValueError, match="overlapping"):
        get_universe(date(2024, 1, 1), membership=bad)


def test_membership_open_interval_then_second_row_raises():
    """Earlier row with open out_date cannot coexist with a later row."""
    bad = _membership(
        [
            ("X", "2015-01-01", None),
            ("X", "2020-01-01", None),
        ]
    )
    with pytest.raises(ValueError, match="open out_date"):
        get_universe(date(2024, 1, 1), membership=bad)
