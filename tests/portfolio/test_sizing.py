import numpy as np
import pandas as pd
import pytest

from src.portfolio.sizing import (
    equal_weight_top_frac,
    inverse_vol_top_frac,
    pred_x_invvol_top_frac,
    prediction_weighted_top_frac,
    rank_weighted_top_frac,
)


@pytest.fixture(autouse=True)
def _stub_pit(monkeypatch):
    """Bypass PIT filter for unit tests — all tickers 'valid' on any date."""
    from src.portfolio import sizing as sizing_mod

    def _all_valid(row):
        return row.dropna()

    monkeypatch.setattr(sizing_mod, "_pit_valid", _all_valid)


def _scores(rows: list[list[float]], tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, index=pd.date_range("2024-01-31", periods=len(rows), freq="ME"),
        columns=tickers,
    )


# ---- equal_weight_top_frac ---------------------------------------------


def test_equal_weight_top_10_of_10_tickers():
    """Top 10% of 10 tickers = 1 ticker, weight = 1.0 for the highest score."""
    scores = _scores([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
                     tickers=[f"T{i}" for i in range(10)])
    w = equal_weight_top_frac(scores, top_frac=0.1)
    # T9 has score 10 → highest → weight 1.0
    assert w.iloc[0, 9] == pytest.approx(1.0)
    assert (w.iloc[0].drop(index="T9") == 0).all()


def test_equal_weight_top_30_of_10():
    """Top 30% of 10 = top 3, each weight 1/3."""
    scores = _scores([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
                     tickers=[f"T{i}" for i in range(10)])
    w = equal_weight_top_frac(scores, top_frac=0.3)
    top3 = ["T7", "T8", "T9"]
    for t in top3:
        assert w.iloc[0][t] == pytest.approx(1 / 3)
    others = [f"T{i}" for i in range(7)]
    for t in others:
        assert w.iloc[0][t] == 0


def test_weights_sum_to_one():
    scores = _scores([[5, 3, 7, 1, 9, 2]], tickers=list("ABCDEF"))
    w = equal_weight_top_frac(scores, top_frac=0.5)
    assert w.iloc[0].sum() == pytest.approx(1.0)


# ---- rank_weighted_top_frac --------------------------------------------


def test_rank_weighted_favors_higher_scores():
    """Highest-scored gets highest weight; k-th highest gets lowest."""
    scores = _scores([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
                     tickers=[f"T{i}" for i in range(10)])
    w = rank_weighted_top_frac(scores, top_frac=0.3)
    top3 = ["T7", "T8", "T9"]  # scores 8, 9, 10 respectively
    # Rank sum 1+2+3 = 6, so weights are 1/6, 2/6, 3/6
    assert w.iloc[0]["T9"] == pytest.approx(3 / 6)   # highest score → rank 3
    assert w.iloc[0]["T8"] == pytest.approx(2 / 6)
    assert w.iloc[0]["T7"] == pytest.approx(1 / 6)


def test_rank_weighted_sum_is_one():
    scores = _scores([[5, 3, 7, 1, 9, 2]], tickers=list("ABCDEF"))
    w = rank_weighted_top_frac(scores, top_frac=0.5)
    assert w.iloc[0].sum() == pytest.approx(1.0)


# ---- prediction_weighted_top_frac --------------------------------------


def test_prediction_weighted_reflects_magnitude():
    """Weight is proportional to (score - min_top_score)."""
    scores = _scores([[1, 5, 10]], tickers=["A", "B", "C"])
    w = prediction_weighted_top_frac(scores, top_frac=2/3)  # top 2 = B, C
    # min_top = 5; shifted: B=0, C=5; total=5; weights B=0, C=1
    assert w.iloc[0]["A"] == 0
    assert w.iloc[0]["B"] == pytest.approx(0.0)
    assert w.iloc[0]["C"] == pytest.approx(1.0)


def test_prediction_weighted_falls_back_to_equal_when_tied():
    """All top-frac scores identical → equal-weight fallback."""
    scores = _scores([[5, 5, 5, 1, 1, 1]], tickers=list("ABCDEF"))
    w = prediction_weighted_top_frac(scores, top_frac=0.5)  # top 3 all 5
    for t in "ABC":
        assert w.iloc[0][t] == pytest.approx(1/3)


# ---- inverse_vol_top_frac ----------------------------------------------


def test_inverse_vol_favors_low_vol_names():
    scores = _scores([[10, 20, 30]], tickers=["A", "B", "C"])
    vols = _scores([[0.1, 0.2, 0.5]], tickers=["A", "B", "C"])
    # Top-frac 1.0 → all three, then weight ∝ 1/σ
    w = inverse_vol_top_frac(scores, vols, top_frac=1.0)
    # inv_vol: A=10, B=5, C=2; sum=17; weights ≈ 0.588, 0.294, 0.118
    assert w.iloc[0]["A"] > w.iloc[0]["B"] > w.iloc[0]["C"]
    assert w.iloc[0]["A"] == pytest.approx(10 / 17)


def test_inverse_vol_handles_zero_vol_as_nan():
    """A ticker with zero vol is silently dropped, not divided-by-zero."""
    scores = _scores([[10, 20, 30]], tickers=["A", "B", "C"])
    vols = _scores([[0.1, 0.0, 0.5]], tickers=["A", "B", "C"])
    w = inverse_vol_top_frac(scores, vols, top_frac=1.0)
    assert w.iloc[0]["B"] == 0.0
    # A and C partition the weight
    assert w.iloc[0]["A"] + w.iloc[0]["C"] == pytest.approx(1.0)


# ---- pred_x_invvol_top_frac --------------------------------------------


def test_pred_x_invvol_combines():
    """Weight ∝ (score - min) × (1/σ)."""
    scores = _scores([[10, 20, 30]], tickers=["A", "B", "C"])
    vols = _scores([[0.1, 0.2, 0.3]], tickers=["A", "B", "C"])
    w = pred_x_invvol_top_frac(scores, vols, top_frac=1.0)
    # shifted: A=0, B=10, C=20; inv_vol: A=10, B=5, C=3.33
    # combined: A=0, B=50, C=66.67; total=116.67
    # weights: A=0, B≈0.428, C≈0.571
    assert w.iloc[0]["A"] == pytest.approx(0.0)
    assert w.iloc[0]["C"] > w.iloc[0]["B"]
    assert w.iloc[0].sum() == pytest.approx(1.0)
