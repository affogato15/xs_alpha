"""Integration test: run the Phase 2 smoke and assert all numbers are finite.

Skips if the OHLCV / feature caches are not populated.
"""

import math
from datetime import date
from pathlib import Path

import pytest

from src.settings import BASE_DIR

CACHE_DIR = BASE_DIR / "data" / "ohlcv"
FEATURES_DIR = BASE_DIR / "data" / "features"


def _caches_ready() -> bool:
    if not CACHE_DIR.exists() or len(list(CACHE_DIR.glob("*.parquet"))) < 100:
        return False
    if not FEATURES_DIR.exists() or not any(FEATURES_DIR.glob("matrix_*.parquet")):
        return False
    from src.universe.pit import get_universe

    universe = get_universe(date.today())
    cached = {p.stem for p in CACHE_DIR.glob("*.parquet")}
    return len(universe) > 0 and cached >= set(universe)


pytestmark = pytest.mark.skipif(
    not _caches_ready(),
    reason="OHLCV/feature caches not warmed for the full universe",
)


def test_smoke_phase2_runs_end_to_end():
    from scripts.smoke_phase2 import run

    result = run(verbose=False)

    for key in [
        "ridge_ic",
        "lgbm_ic",
        "ridge_net_sharpe",
        "lgbm_net_sharpe",
        "ridge_net_mdd",
        "lgbm_net_mdd",
        "ridge_dsr",
        "lgbm_dsr",
        "ridge_mean_turnover",
        "lgbm_mean_turnover",
    ]:
        val = result[key]
        assert math.isfinite(val), f"{key} = {val} not finite"

    for key in ["ridge_ic_ci", "lgbm_ic_ci", "ridge_net_sharpe_ci", "lgbm_net_sharpe_ci"]:
        low, high = result[key]
        assert math.isfinite(low) and math.isfinite(high), f"{key} contains non-finite value"
        assert low <= high, f"{key} CI is inverted: {low} > {high}"

    assert 0 <= result["ridge_placebo_percentile"] <= 1
    assert 0 <= result["lgbm_placebo_percentile"] <= 1

    report = result["report"]
    assert set(report.index) >= {"ridge", "lgbm", "spy", "equal_weight"}
    for row in report.index:
        for col in ["ann_return", "ann_vol", "sharpe", "sortino", "max_dd", "calmar"]:
            v = float(report.loc[row, col])
            assert math.isfinite(v), f"report[{row!r}, {col!r}] = {v}"
