from datetime import date

import pandas as pd
import pytest

from src.universe.pit_source import normalise_sp500_source


def _raw(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["ticker", "start_date", "end_date"])


def test_columns_renamed():
    df = _raw([("A", "2018-01-01", "")])
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    assert list(out.columns) == ["ticker", "in_date", "out_date"]


def test_row_before_window_dropped():
    df = _raw(
        [
            ("OLD", "1996-01-01", "2010-06-30"),   # fully before window
            ("KEEP", "2015-01-01", ""),
        ]
    )
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    assert out["ticker"].tolist() == ["KEEP"]


def test_row_after_window_dropped():
    df = _raw(
        [
            ("FUTURE", "2030-01-01", ""),
            ("KEEP", "2015-01-01", ""),
        ]
    )
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    assert out["ticker"].tolist() == ["KEEP"]


def test_in_date_clipped_to_window_start():
    """A ticker that joined 2000 with a 2015+ window shows in_date=2015-01-01."""
    df = _raw([("OLDTIMER", "2000-06-05", "")])
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    assert out["in_date"].iloc[0] == pd.Timestamp("2015-01-01")


def test_out_date_clipped_only_for_closed_rows():
    df = _raw(
        [
            ("STILL", "2015-01-01", ""),                        # open, kept open
            ("CLOSED_LATER", "2015-01-01", "2030-06-30"),       # clip to window_end
            ("CLOSED_INSIDE", "2015-01-01", "2020-06-30"),      # keep as-is
        ]
    )
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    values = out.set_index("ticker")["out_date"]
    assert pd.isna(values["STILL"])
    assert values["CLOSED_LATER"] == pd.Timestamp("2026-01-01")
    assert values["CLOSED_INSIDE"] == pd.Timestamp("2020-06-30")


def test_re_entry_preserved():
    """A ticker with two rows keeps both."""
    df = _raw(
        [
            ("REENT", "2015-03-23", "2020-01-05"),
            ("REENT", "2022-06-01", ""),
        ]
    )
    out = normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))
    assert (out["ticker"] == "REENT").sum() == 2


def test_reversed_window_raises():
    df = _raw([("A", "2020-01-01", "")])
    with pytest.raises(ValueError, match="window_start"):
        normalise_sp500_source(df, date(2026, 1, 1), date(2015, 1, 1))


def test_missing_columns_rejected():
    df = pd.DataFrame({"ticker": ["A"], "start_date": ["2015-01-01"]})  # no end_date
    with pytest.raises(ValueError, match="missing"):
        normalise_sp500_source(df, date(2015, 1, 1), date(2026, 1, 1))


def test_realistic_snapshot_shape():
    """Sanity check against the frozen source snapshot."""
    from pathlib import Path

    from src.settings import CONFIGS_DIR

    raw = pd.read_csv(
        CONFIGS_DIR / "sp500_ticker_start_end.csv",
        comment="#",
        dtype={"ticker": str, "start_date": str, "end_date": str},
        keep_default_na=False,
    )
    out = normalise_sp500_source(raw, date(2015, 1, 1), date(2026, 9, 14))
    assert 500 < len(out) < 1000, f"expected 500-1000 rows, got {len(out)}"
    assert 500 < out["ticker"].nunique() < 900
    # About half the rows should be still-in-index today.
    open_frac = out["out_date"].isna().mean()
    assert 0.4 < open_frac < 0.7
