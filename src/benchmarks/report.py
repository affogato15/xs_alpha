"""Reporting: strategy vs benchmark comparison table."""

from __future__ import annotations

import pandas as pd

from src.metrics.portfolio import calmar, max_drawdown, sharpe, sortino

REPORT_COLUMNS = [
    "n",
    "ann_return",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_dd",
    "calmar",
]


def benchmark_report(
    strategy_returns: pd.Series,
    benchmarks: dict[str, pd.Series],
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Compute a comparison table: strategy vs each benchmark on standard metrics.

    Both `strategy_returns` and each benchmark are dropped of NaN independently,
    so the report reflects each series' usable window.
    """
    rows: dict[str, dict[str, float]] = {}
    for name, r in [("strategy", strategy_returns), *benchmarks.items()]:
        r_clean = r.dropna()
        if len(r_clean) < 2:
            rows[name] = {c: float("nan") for c in REPORT_COLUMNS}
            rows[name]["n"] = float(len(r_clean))
            continue
        total = float((1.0 + r_clean).prod() - 1.0)
        ann_return = (1.0 + total) ** (periods_per_year / len(r_clean)) - 1.0
        ann_vol = float(r_clean.std(ddof=1) * (periods_per_year ** 0.5))
        rows[name] = {
            "n": float(len(r_clean)),
            "ann_return": float(ann_return),
            "ann_vol": ann_vol,
            "sharpe": sharpe(r_clean, periods_per_year=periods_per_year),
            "sortino": sortino(r_clean, periods_per_year=periods_per_year),
            "max_dd": max_drawdown(r_clean),
            "calmar": calmar(r_clean, periods_per_year=periods_per_year),
        }
    return pd.DataFrame(rows).T[REPORT_COLUMNS]
