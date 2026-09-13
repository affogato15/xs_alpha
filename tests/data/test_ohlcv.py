from datetime import date

import pandas as pd
import pytest

from src.data import ohlcv as ohlcv_mod
from src.data.ohlcv import get_ohlcv
from src.data.invariants import REQUIRED_COLUMNS


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ohlcv_mod, "OHLCV_DIR", tmp_path)
    return tmp_path


def _fake_ohlcv(ticker: str, start: date, end: date) -> pd.DataFrame:
    idx = pd.bdate_range(start, end, name="date")
    n = len(idx)
    base = float(sum(ord(c) for c in ticker))
    return pd.DataFrame(
        {
            "open": [base + i for i in range(n)],
            "high": [base + i + 0.5 for i in range(n)],
            "low": [base + i - 0.5 for i in range(n)],
            "close": [base + i + 0.1 for i in range(n)],
            "volume": [1_000_000 + i for i in range(n)],
        },
        index=idx,
    )


def test_first_call_writes_parquet(cache_dir):
    df = get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 6, 30), fetcher=_fake_ohlcv)
    assert (cache_dir / "AAPL.parquet").exists()
    assert not df.empty
    assert set(df.columns) == {"date", "ticker", *REQUIRED_COLUMNS}
    assert (df["ticker"] == "AAPL").all()


def test_second_call_hits_cache(cache_dir):
    calls: list[tuple[str, date, date]] = []

    def counting(ticker: str, start: date, end: date) -> pd.DataFrame:
        calls.append((ticker, start, end))
        return _fake_ohlcv(ticker, start, end)

    start, end = date(2024, 1, 1), date(2024, 6, 30)
    df1 = get_ohlcv(["AAPL"], start, end, fetcher=counting)
    df2 = get_ohlcv(["AAPL"], start, end, fetcher=counting)

    assert len(calls) == 1, "second call must not invoke the fetcher"
    pd.testing.assert_frame_equal(df1, df2)


def test_narrower_window_after_cache_uses_cache(cache_dir):
    calls: list[tuple] = []

    def counting(t, s, e):
        calls.append((t, s, e))
        return _fake_ohlcv(t, s, e)

    get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 12, 31), fetcher=counting)
    df = get_ohlcv(["AAPL"], date(2024, 3, 1), date(2024, 3, 31), fetcher=counting)

    assert len(calls) == 1
    assert df["date"].min() >= pd.Timestamp("2024-03-01")
    assert df["date"].max() <= pd.Timestamp("2024-03-31")


def test_wider_window_refetches(cache_dir):
    calls: list[tuple] = []

    def counting(t, s, e):
        calls.append((t, s, e))
        return _fake_ohlcv(t, s, e)

    get_ohlcv(["AAPL"], date(2024, 6, 1), date(2024, 6, 30), fetcher=counting)
    get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 12, 31), fetcher=counting)

    assert len(calls) == 2


def test_multi_ticker_long_format(cache_dir):
    df = get_ohlcv(
        ["AAPL", "MSFT", "GOOG", "AMZN", "META"],
        date(2023, 1, 1),
        date(2024, 12, 31),
        fetcher=_fake_ohlcv,
    )
    assert set(df["ticker"].unique()) == {"AAPL", "MSFT", "GOOG", "AMZN", "META"}
    assert df.groupby("ticker").size().nunique() == 1  # same length per ticker

    for ticker in df["ticker"].unique():
        assert (cache_dir / f"{ticker}.parquet").exists()


def test_invalid_range_rejected(cache_dir):
    with pytest.raises(ValueError):
        get_ohlcv(["AAPL"], date(2024, 6, 30), date(2024, 1, 1), fetcher=_fake_ohlcv)


def test_acceptance_five_tickers_two_years(cache_dir):
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
    start, end = date(2023, 1, 1), date(2024, 12, 31)

    df = get_ohlcv(tickers, start, end, fetcher=_fake_ohlcv)

    assert set(df["ticker"].unique()) == set(tickers)
    for ticker in tickers:
        assert (cache_dir / f"{ticker}.parquet").exists()

    calls: list[tuple] = []

    def counting(t, s, e):
        calls.append((t, s, e))
        return _fake_ohlcv(t, s, e)

    df2 = get_ohlcv(tickers, start, end, fetcher=counting)
    assert calls == [], "second call must not hit network"
    pd.testing.assert_frame_equal(df, df2)
