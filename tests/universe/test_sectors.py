import pytest

from src.universe.sectors import (
    UNKNOWN_SECTOR,
    all_sectors,
    load_sector_map,
    sector_of,
)


def test_load_sector_map_returns_reasonable_shape():
    m = load_sector_map()
    assert 400 < len(m) < 600, f"expected ~500 tickers, got {len(m)}"
    # 11 canonical GICS sectors
    assert 8 <= len(set(m.values())) <= 12


def test_known_ticker_lookups():
    m = load_sector_map()
    # AAPL and MSFT are in Information Technology
    assert "AAPL" in m
    assert m["AAPL"] == "Information Technology"
    assert m["MSFT"] == "Information Technology"
    # JPM is in Financials
    assert m["JPM"] == "Financials"


def test_sector_of_helper_falls_back_to_unknown():
    assert sector_of("DEFINITELY_NOT_A_REAL_TICKER") == UNKNOWN_SECTOR


def test_sector_of_matches_map_for_known():
    m = load_sector_map()
    for t in ["AAPL", "JPM", "JNJ"]:
        assert sector_of(t) == m[t]


def test_all_sectors_returns_sorted_unique():
    s = all_sectors()
    assert s == sorted(s)
    assert len(s) == len(set(s))
    assert "Information Technology" in s
    assert "Financials" in s
