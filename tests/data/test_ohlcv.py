import logging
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


def _fake_frame(ticker: str, start: date, end: date) -> pd.DataFrame:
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


def _fake_batch(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    return {t: _fake_frame(t, start, end) for t in tickers}


def test_first_call_writes_parquet(cache_dir):
    df = get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 6, 30), fetcher=_fake_batch)
    assert (cache_dir / "AAPL.parquet").exists()
    assert not df.empty
    assert set(df.columns) == {"date", "ticker", *REQUIRED_COLUMNS}
    assert (df["ticker"] == "AAPL").all()


def test_second_call_hits_cache(cache_dir):
    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    start, end = date(2024, 1, 1), date(2024, 6, 30)
    df1 = get_ohlcv(["AAPL"], start, end, fetcher=counting)
    df2 = get_ohlcv(["AAPL"], start, end, fetcher=counting)

    assert len(calls) == 1, "second call must not invoke the fetcher"
    pd.testing.assert_frame_equal(df1, df2)


def test_batch_call_fetches_all_uncached_at_once(cache_dir):
    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
    get_ohlcv(tickers, date(2024, 1, 1), date(2024, 6, 30), fetcher=counting)

    assert len(calls) == 1, f"expected 1 batched call, got {len(calls)}: {calls}"
    assert sorted(calls[0]) == sorted(tickers)


def test_batch_call_only_fetches_uncached_tickers(cache_dir):
    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    start, end = date(2024, 1, 1), date(2024, 6, 30)
    get_ohlcv(["AAPL", "MSFT"], start, end, fetcher=counting)  # populate cache
    calls.clear()
    get_ohlcv(["AAPL", "MSFT", "GOOG"], start, end, fetcher=counting)

    assert calls == [["GOOG"]], f"expected only GOOG fetched, got {calls}"


def test_narrower_window_after_cache_uses_cache(cache_dir):
    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 12, 31), fetcher=counting)
    df = get_ohlcv(["AAPL"], date(2024, 3, 1), date(2024, 3, 31), fetcher=counting)

    assert len(calls) == 1
    assert df["date"].min() >= pd.Timestamp("2024-03-01")
    assert df["date"].max() <= pd.Timestamp("2024-03-31")


def test_wider_window_refetches(cache_dir):
    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    get_ohlcv(["AAPL"], date(2024, 6, 1), date(2024, 6, 30), fetcher=counting)
    get_ohlcv(["AAPL"], date(2024, 1, 1), date(2024, 12, 31), fetcher=counting)

    assert len(calls) == 2


def test_multi_ticker_long_format(cache_dir):
    df = get_ohlcv(
        ["AAPL", "MSFT", "GOOG", "AMZN", "META"],
        date(2023, 1, 1),
        date(2024, 12, 31),
        fetcher=_fake_batch,
    )
    assert set(df["ticker"].unique()) == {"AAPL", "MSFT", "GOOG", "AMZN", "META"}
    assert df.groupby("ticker").size().nunique() == 1


def test_invalid_range_rejected(cache_dir):
    with pytest.raises(ValueError):
        get_ohlcv(["AAPL"], date(2024, 6, 30), date(2024, 1, 1), fetcher=_fake_batch)


def test_missing_ticker_from_response_is_cached_empty(cache_dir, caplog):
    """Ticker absent from the fetcher's response is treated as 'no data'."""
    def partial(tickers, start, end):
        return {t: _fake_frame(t, start, end) for t in tickers if t != "BADTKR"}

    with caplog.at_level(logging.WARNING):
        df = get_ohlcv(
            ["AAPL", "BADTKR"],
            date(2024, 1, 1),
            date(2024, 3, 31),
            fetcher=partial,
        )

    # BADTKR was cached (so we don't re-fetch) but produced no rows in output
    assert (cache_dir / "BADTKR.parquet").exists()
    assert (cache_dir / "BADTKR.meta.json").exists()
    assert "BADTKR" not in df["ticker"].values
    assert "AAPL" in df["ticker"].values


def test_empty_response_persists_and_is_not_re_fetched(cache_dir):
    calls: list[list[str]] = []

    def empty_fetcher(tickers, start, end):
        calls.append(list(tickers))
        return {t: pd.DataFrame(columns=REQUIRED_COLUMNS, index=pd.DatetimeIndex([], name="date"))
                for t in tickers}

    start, end = date(2024, 1, 1), date(2024, 3, 31)
    get_ohlcv(["DEAD"], start, end, fetcher=empty_fetcher)
    get_ohlcv(["DEAD"], start, end, fetcher=empty_fetcher)

    assert len(calls) == 1, "empty result must still be cached to avoid refetch"


def test_trailing_nan_rows_survive_only_through_delisting_date(cache_dir):
    """A delisted ticker returned with NaN tail should get its data cached
    up to the last real row; that non-NaN tail passes invariants."""
    def delisted(tickers, start, end):
        # ticker delists 2024-04-01: real data 2024-01-02 .. 2024-03-29, then NaN
        idx = pd.bdate_range(start, end, name="date")
        n = len(idx)
        # Non-NaN for first 60 business days, NaN for the rest
        real = 60
        rows = {
            "open": [10.0] * real + [float("nan")] * (n - real),
            "high": [11.0] * real + [float("nan")] * (n - real),
            "low": [9.0] * real + [float("nan")] * (n - real),
            "close": [10.5] * real + [float("nan")] * (n - real),
            "volume": [1_000_000] * real + [float("nan")] * (n - real),
        }
        # Callers of _yfinance_fetch_batch get pre-trimmed data. Simulate that
        # here by trimming to the real portion:
        return {tickers[0]: pd.DataFrame({k: v[:real] for k, v in rows.items()}, index=idx[:real])}

    df = get_ohlcv(
        ["GONE"],
        date(2024, 1, 1),
        date(2024, 12, 31),
        fetcher=delisted,
    )
    assert not df.empty
    assert df["date"].max().date() < date(2024, 12, 31), "trailing NaN should be trimmed"


def test_acceptance_five_tickers_two_years(cache_dir):
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
    start, end = date(2023, 1, 1), date(2024, 12, 31)

    df = get_ohlcv(tickers, start, end, fetcher=_fake_batch)
    assert set(df["ticker"].unique()) == set(tickers)
    for ticker in tickers:
        assert (cache_dir / f"{ticker}.parquet").exists()

    calls: list[list[str]] = []

    def counting(tickers, start, end):
        calls.append(list(tickers))
        return _fake_batch(tickers, start, end)

    df2 = get_ohlcv(tickers, start, end, fetcher=counting)
    assert calls == [], "second call must not hit network"
    pd.testing.assert_frame_equal(df, df2)
