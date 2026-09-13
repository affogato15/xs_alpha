"""Integration test: run the Phase 0 smoke and assert all numbers are finite.

This is the only test in the suite that touches real data (the on-disk
parquet cache under `data/ohlcv/`). It is expected to be slow relative to
the pure unit tests (a few seconds) and to require the cache populated by
`scripts/smoke_phase0.py` or by prior `get_ohlcv` calls over the universe.
"""

import math
from pathlib import Path

import pytest

from src.settings import BASE_DIR

CACHE_DIR = BASE_DIR / "data" / "ohlcv"

pytestmark = pytest.mark.skipif(
    not CACHE_DIR.exists() or not any(CACHE_DIR.glob("*.parquet")),
    reason="no OHLCV cache — run scripts/smoke_phase0.py first",
)


def test_smoke_phase0_runs_end_to_end():
    from scripts.smoke_phase0 import run

    result = run(verbose=False)

    # Metadata sanity
    assert result["n_days"] > 500, "expected at least a couple of years of data"
    assert result["n_dev_days"] > 200
    assert result["n_folds_evaluated"] >= 3

    # Every scalar metric is finite.
    for key in [
        "ic_mean",
        "gross_sharpe",
        "net_sharpe",
        "gross_mdd",
        "net_mdd",
        "mean_turnover",
        "top_decile_minus_universe",
        "shuffled_ic",
        "real_ic",
    ]:
        val = result[key]
        assert math.isfinite(val), f"{key} = {val} is not finite"

    # Cost drag: net Sharpe <= gross Sharpe (equality possible if turnover ~ 0).
    assert result["net_sharpe"] <= result["gross_sharpe"] + 1e-9

    # Max drawdown: costs can only make it worse (deeper or equal).
    assert result["net_mdd"] >= result["gross_mdd"] - 1e-9

    # Shuffled-target IC must be near zero (leakage tripwire).
    assert abs(result["shuffled_ic"]) < 0.02

    # Report shape: strategy + 5 benchmarks.
    report = result["report"]
    assert list(report.index) == [
        "strategy",
        "spy",
        "equal_weight",
        "momentum_12_1",
        "low_vol",
        "naive_blend",
    ]
    # Every reported metric is finite.
    for row in report.index:
        for col in ["ann_return", "ann_vol", "sharpe", "sortino", "max_dd", "calmar"]:
            v = float(report.loc[row, col])
            assert math.isfinite(v), f"report[{row!r}, {col!r}] = {v}"
