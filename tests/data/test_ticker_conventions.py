"""Assertions about how our OHLCV cache handles known ticker renames.

These tests read from the on-disk cache (populated by the Phase 1 warmup)
rather than hitting the network. If the cache is not warmed, they skip.
"""

from datetime import date
from pathlib import Path

import pytest

from src.data.ohlcv import OHLCV_DIR, _load_cache

pytestmark = pytest.mark.skipif(
    not OHLCV_DIR.exists() or not (OHLCV_DIR / "META.parquet").exists(),
    reason="OHLCV cache not warmed for the full universe",
)


def test_meta_history_extends_back_to_facebook_era():
    """yfinance serves Facebook's pre-2022 history under META. Cached META
    must include rows from 2015 through the rename date."""
    df = _load_cache("META")
    assert not df.empty
    assert df.index.min().date() <= date(2015, 1, 5)
    assert df.index.max().date() >= date(2022, 6, 9)
    # A single connected series across the rename — no big gap.
    assert (df.index.to_series().diff().dt.days.dropna().max() < 10), (
        "unexpected long gap in META price history around the rename"
    )


def test_fb_symbol_is_orphaned_after_rename():
    """Once META took over Facebook's history, the FB ticker was later
    reassigned to an unrelated company. We simply document this: cached FB
    should not contain pre-rename Facebook rows."""
    path = OHLCV_DIR / "FB.parquet"
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("FB has no cached data — reuse hasn't produced data yet")
    df = _load_cache("FB")
    if df.empty:
        pytest.skip("FB cached as empty")
    # Whatever is now under FB, it must not be pretending to be pre-2022 FB.
    assert df.index.min().date() > date(2022, 6, 9), (
        f"FB cache starts at {df.index.min().date()} — that's during Facebook's tenure. "
        f"yfinance semantics changed?"
    )


def test_goog_and_googl_both_have_full_history():
    """GOOG (Class C, non-voting) and GOOGL (Class A, voting) are both S&P
    500 members and both have full 2015+ history. They are legitimately
    treated as two separate tickers."""
    for ticker in ["GOOG", "GOOGL"]:
        df = _load_cache(ticker)
        assert not df.empty, f"{ticker} cache is empty"
        assert df.index.min().date() <= date(2015, 1, 5), f"{ticker} history starts too late"
