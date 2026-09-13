import numpy as np
import pandas as pd
import pytest

from src.metrics.cross_section import rank_ic, top_decile_minus_universe


def _xs_series(values_by_date: dict[str, dict[str, float]]) -> pd.Series:
    rows = []
    for d, per_ticker in values_by_date.items():
        for t, v in per_ticker.items():
            rows.append((pd.Timestamp(d), t, v))
    df = pd.DataFrame(rows, columns=["date", "ticker", "v"]).set_index(["date", "ticker"])
    return df["v"]


def test_rank_ic_perfect_positive():
    preds = _xs_series({
        "2024-01-01": {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5},
        "2024-01-02": {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5},
    })
    targets = preds.copy()
    r = rank_ic(preds, targets)
    assert r.mean == pytest.approx(1.0)
    assert r.n_dates == 2


def test_rank_ic_perfect_negative():
    preds = _xs_series({"2024-01-01": {"A": 1, "B": 2, "C": 3}})
    targets = _xs_series({"2024-01-01": {"A": 3, "B": 2, "C": 1}})
    r = rank_ic(preds, targets)
    assert r.mean == pytest.approx(-1.0)


def test_rank_ic_uses_ranks_not_values():
    """Spearman IC is scale-invariant — a monotonic transform of preds must not change IC."""
    preds = _xs_series({
        "2024-01-01": {"A": 1, "B": 2, "C": 3, "D": 4},
        "2024-01-02": {"A": 4, "B": 3, "C": 2, "D": 1},
    })
    targets = _xs_series({
        "2024-01-01": {"A": 10, "B": 20, "C": 40, "D": 80},   # monotone in preds
        "2024-01-02": {"A": 80, "B": 40, "C": 20, "D": 10},   # monotone in preds
    })
    r = rank_ic(preds, targets)
    assert r.mean == pytest.approx(1.0)


def test_rank_ic_drops_nan_pairs():
    preds = _xs_series({"2024-01-01": {"A": 1, "B": 2, "C": 3}})
    targets = _xs_series({"2024-01-01": {"A": 1, "B": float("nan"), "C": 3}})
    r = rank_ic(preds, targets)
    assert r.n_dates == 1
    assert r.mean == pytest.approx(1.0)


def test_rank_ic_requires_multiindex():
    preds = pd.Series([1, 2, 3])
    targets = pd.Series([1, 2, 3])
    with pytest.raises(ValueError, match="MultiIndex"):
        rank_ic(preds, targets)


def test_top_decile_minus_universe_perfect():
    """When pred ranks match target ranks, top decile has the highest targets."""
    rng = np.random.default_rng(0)
    tickers = [f"T{i:02d}" for i in range(50)]
    dates = pd.date_range("2024-01-01", periods=20)
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    targets = pd.Series(rng.standard_normal(len(idx)), index=idx)
    preds = targets.copy()   # perfect predictor

    diff = top_decile_minus_universe(preds, targets, quantile=0.9)
    assert diff > 0


def test_top_decile_minus_universe_random_is_small():
    rng = np.random.default_rng(42)
    tickers = [f"T{i:02d}" for i in range(50)]
    dates = pd.date_range("2024-01-01", periods=100)
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    preds = pd.Series(rng.standard_normal(len(idx)), index=idx)
    targets = pd.Series(rng.standard_normal(len(idx)), index=idx)

    diff = top_decile_minus_universe(preds, targets, quantile=0.9)
    assert abs(diff) < 0.1  # near zero for independent preds/targets over many dates


def test_top_decile_skips_thin_dates():
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-01"), t) for t in "ABC"],
        names=["date", "ticker"],
    )
    preds = pd.Series([1.0, 2.0, 3.0], index=idx)
    targets = pd.Series([1.0, 2.0, 3.0], index=idx)
    with pytest.raises(ValueError, match=">= 10"):
        top_decile_minus_universe(preds, targets)


def test_top_decile_quantile_bounds():
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-01"), t) for t in "ABC"],
        names=["date", "ticker"],
    )
    preds = pd.Series([1.0, 2.0, 3.0], index=idx)
    targets = preds.copy()
    with pytest.raises(ValueError, match="quantile"):
        top_decile_minus_universe(preds, targets, quantile=1.5)
