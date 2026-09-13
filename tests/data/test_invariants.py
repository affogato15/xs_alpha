from datetime import date, timedelta

import pandas as pd
import pytest

from src.data.invariants import InvariantError, validate_ohlcv


def _good_frame(n: int = 5) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n, name="date")
    return pd.DataFrame(
        {
            "open": range(1, n + 1),
            "high": range(2, n + 2),
            "low": [0.5] * n,
            "close": range(1, n + 1),
            "volume": [1_000] * n,
        },
        index=idx,
        dtype=float,
    )


def test_valid_frame_passes():
    validate_ohlcv(_good_frame())


def test_empty_is_vacuously_valid():
    validate_ohlcv(pd.DataFrame())


def test_nan_raises():
    df = _good_frame()
    df.loc[df.index[1], "close"] = float("nan")
    with pytest.raises(InvariantError, match="NaN"):
        validate_ohlcv(df)


def test_missing_column_raises():
    df = _good_frame().drop(columns=["volume"])
    with pytest.raises(InvariantError, match="missing"):
        validate_ohlcv(df)


def test_non_monotonic_raises():
    df = _good_frame()
    df = df.iloc[[0, 2, 1, 3, 4]]
    with pytest.raises(InvariantError, match="monotonic"):
        validate_ohlcv(df)


def test_duplicate_dates_raise():
    df = _good_frame()
    df = pd.concat([df, df.iloc[[0]]]).sort_index()
    with pytest.raises(InvariantError, match="duplicate"):
        validate_ohlcv(df)


def test_future_date_raises():
    df = _good_frame(3)
    future = pd.Timestamp(date.today() + timedelta(days=30))
    df = df.rename(index={df.index[-1]: future})
    with pytest.raises(InvariantError, match="future"):
        validate_ohlcv(df)


def test_non_datetime_index_raises():
    df = _good_frame()
    df.index = range(len(df))
    with pytest.raises(InvariantError, match="DatetimeIndex"):
        validate_ohlcv(df)
