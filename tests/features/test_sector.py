import numpy as np
import pandas as pd
import pytest

from src.features.sector import sector_neutral_rank, sector_neutral_zscore
from src.universe.sectors import UNKNOWN_SECTOR


def _feature_frame(rows: list[list[float]], tickers: list[str]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(rows))
    return pd.DataFrame(rows, index=idx, columns=tickers)


# ---- sector_neutral_rank -------------------------------------------------


def test_rank_within_sector_uses_relative_position():
    """Two sectors, three tickers each, distinct values. Each ticker's rank
    should reflect position within its sector, not universe."""
    df = _feature_frame(
        [[1.0, 2.0, 3.0, 100.0, 200.0, 300.0]],
        ["A", "B", "C", "X", "Y", "Z"],
    )
    sector_map = {"A": "Tech", "B": "Tech", "C": "Tech",
                  "X": "Fin", "Y": "Fin", "Z": "Fin"}
    r = sector_neutral_rank(df, sector_map)
    # Tech: A=lowest → 1/3, B → 2/3, C → 3/3
    # Fin:  X → 1/3, Y → 2/3, Z → 3/3
    assert r.iloc[0]["A"] == pytest.approx(1/3)
    assert r.iloc[0]["B"] == pytest.approx(2/3)
    assert r.iloc[0]["C"] == pytest.approx(1.0)
    assert r.iloc[0]["X"] == pytest.approx(1/3)
    assert r.iloc[0]["Y"] == pytest.approx(2/3)
    assert r.iloc[0]["Z"] == pytest.approx(1.0)


def test_sparse_sector_falls_back_to_universe_rank():
    """Sector with only 2 non-NaN tickers on the date uses universe fallback."""
    df = _feature_frame(
        [[1.0, 2.0, 100.0, 200.0, 300.0]],
        ["A", "B", "X", "Y", "Z"],
    )
    sector_map = {"A": "Tech", "B": "Tech", "X": "Fin", "Y": "Fin", "Z": "Fin"}
    r = sector_neutral_rank(df, sector_map, min_sector_size=3)
    # Tech has only 2 tickers → falls back to universe rank
    # Universe: A=1/5, B=2/5, X=3/5, Y=4/5, Z=5/5
    assert r.iloc[0]["A"] == pytest.approx(0.2)
    assert r.iloc[0]["B"] == pytest.approx(0.4)
    # Fin has 3 tickers → sector rank
    assert r.iloc[0]["X"] == pytest.approx(1/3)
    assert r.iloc[0]["Y"] == pytest.approx(2/3)
    assert r.iloc[0]["Z"] == pytest.approx(1.0)


def test_unknown_sector_ticker_uses_universe_rank():
    df = _feature_frame(
        [[1.0, 2.0, 3.0, 4.0]],
        ["A", "B", "MYSTERY", "C"],
    )
    sector_map = {"A": "Tech", "B": "Tech", "C": "Tech"}
    # MYSTERY not in map → falls back to UNKNOWN → universe rank
    r = sector_neutral_rank(df, sector_map, min_sector_size=3)
    assert r.iloc[0]["MYSTERY"] == pytest.approx(0.75)   # rank 3/4 = 0.75


def test_rank_per_sector_row_mean_close_to_half():
    """For a dense sector, per-date per-sector rank mean is ~0.5 within sector."""
    rng = np.random.default_rng(0)
    n_dates, n_per_sector = 30, 10
    tickers = [f"T{i:02d}" for i in range(2 * n_per_sector)]
    df = pd.DataFrame(
        rng.standard_normal((n_dates, len(tickers))),
        index=pd.date_range("2024-01-01", periods=n_dates),
        columns=tickers,
    )
    half = n_per_sector
    sector_map = {t: "S1" for t in tickers[:half]}
    sector_map.update({t: "S2" for t in tickers[half:]})

    r = sector_neutral_rank(df, sector_map)
    # For S1 subset on any date, mean rank = (n+1)/(2n)
    s1_cols = tickers[:half]
    per_row_mean = r[s1_cols].mean(axis=1)
    expected = (n_per_sector + 1) / (2 * n_per_sector)
    assert np.abs(per_row_mean - expected).max() < 1e-9


# ---- sector_neutral_zscore -----------------------------------------------


def test_zscore_row_mean_zero_within_sector():
    rng = np.random.default_rng(0)
    n_per_sector = 10
    tickers = [f"S1_{i}" for i in range(n_per_sector)] + [f"S2_{i}" for i in range(n_per_sector)]
    df = pd.DataFrame(
        rng.standard_normal((20, len(tickers))),
        index=pd.date_range("2024-01-01", periods=20),
        columns=tickers,
    )
    sector_map = {t: ("S1" if t.startswith("S1") else "S2") for t in tickers}
    z = sector_neutral_zscore(df, sector_map)
    s1_cols = tickers[:n_per_sector]
    s2_cols = tickers[n_per_sector:]
    for cols in (s1_cols, s2_cols):
        per_row_mean = z[cols].mean(axis=1)
        np.testing.assert_allclose(per_row_mean.to_numpy(), 0.0, atol=1e-12)


def test_zscore_row_std_close_to_one_within_sector():
    rng = np.random.default_rng(0)
    n_per_sector = 10
    tickers = [f"S1_{i}" for i in range(n_per_sector)] + [f"S2_{i}" for i in range(n_per_sector)]
    df = pd.DataFrame(
        rng.standard_normal((15, len(tickers))),
        index=pd.date_range("2024-01-01", periods=15),
        columns=tickers,
    )
    sector_map = {t: ("S1" if t.startswith("S1") else "S2") for t in tickers}
    z = sector_neutral_zscore(df, sector_map)
    s1_cols = tickers[:n_per_sector]
    per_row_std = z[s1_cols].std(axis=1, ddof=1)
    np.testing.assert_allclose(per_row_std.to_numpy(), 1.0, atol=1e-12)


def test_zscore_sparse_sector_falls_back_to_universe():
    df = _feature_frame(
        [[1.0, 2.0, 100.0, 200.0, 300.0]],
        ["A", "B", "X", "Y", "Z"],
    )
    sector_map = {"A": "Tech", "B": "Tech", "X": "Fin", "Y": "Fin", "Z": "Fin"}
    z = sector_neutral_zscore(df, sector_map, min_sector_size=3)
    # Tech (2 tickers) falls back to universe zscore
    universe_z = (df - df.mean(axis=1).values[:, None]) / df.std(axis=1, ddof=1).values[:, None]
    for t in ["A", "B"]:
        assert z.iloc[0][t] == pytest.approx(universe_z.iloc[0][t])


def test_zscore_with_unknown_sector_uses_universe():
    df = _feature_frame(
        [[1.0, 2.0, 3.0, 4.0, 5.0]],
        ["A", "B", "MYSTERY", "C", "D"],
    )
    sector_map = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Tech"}
    # MYSTERY unknown, gets universe fallback
    z = sector_neutral_zscore(df, sector_map, min_sector_size=3)
    universe_z = (df - df.mean(axis=1).values[:, None]) / df.std(axis=1, ddof=1).values[:, None]
    assert z.iloc[0]["MYSTERY"] == pytest.approx(universe_z.iloc[0]["MYSTERY"])
