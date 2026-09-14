"""Phase 4.0 IC → Sharpe attribution.

Decompose where the current top-decile-monthly-EW portfolio construction
loses the A3 IC (+0.025) on its way to Sharpe (0.75). Six configurations
vary three axes independently:

- top-decile vs top-30% vs continuous-above-median (discretisation)
- monthly vs weekly (rebalance frequency)
- equal-weight vs prediction-weighted (weight scheme)

Fixed A3 LightGBM OOS predictions from Phase 3.F walk-forward — model
retraining is out of scope. Predictions are cached to
`data/predictions/a3_lgbm_val_preds.parquet` so downstream Phase 4
scripts can reuse without regenerating.

Locked-test not read.

Usage: ``uv run python scripts/ic_to_sharpe_attribution.py``
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.benchmarks.suite import long_to_wide_close
from src.costs import apply_costs, turnover_from_weights
from src.data.ohlcv import get_ohlcv
from src.features.build import PHASE_3_FULL_FEATURES, load_or_build_feature_matrix
from src.features.targets import TARGET_HORIZON, load_or_build_targets, pit_membership_matrix
from src.leakage.checks import add_noise_feature
from src.metrics.bootstrap import block_bootstrap_sharpe
from src.metrics.portfolio import max_drawdown, sharpe
from src.models.lightgbm_regression import train_lgbm
from src.models.wfcv import walk_forward_train_eval
from src.settings import BASE_DIR, CONFIGS_DIR
from src.universe.pit import get_universe, universe_union
from src.universe.sectors import load_sector_map
from src.validation.splits import make_split

N_FOLDS = 5
NOISE_SEED = 42
BOOTSTRAP_N = 2000

PREDS_CACHE = BASE_DIR / "data" / "predictions" / "a3_lgbm_val_preds.parquet"


# ---------- Weight assignment strategies --------------------------------


def _apply_pit_filter(row: pd.Series) -> pd.Series:
    pit = set(get_universe(row.name.date()))
    return row[row.index.isin(pit)]


def top_pct_equal_weight(scores: pd.DataFrame, top_pct: float) -> pd.DataFrame:
    def _row(row):
        valid = _apply_pit_filter(row).dropna()
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_pct))
        top = valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[top.index] = 1.0 / len(top)
        return w
    return scores.apply(_row, axis=1)


def top_pct_pred_weighted(scores: pd.DataFrame, top_pct: float) -> pd.DataFrame:
    def _row(row):
        valid = _apply_pit_filter(row).dropna()
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_pct))
        top = valid.nlargest(k)
        # Shift to non-negative, then normalise
        shifted = top - top.min()
        total = shifted.sum()
        weights = shifted / total if total > 0 else pd.Series(1.0 / len(top), index=top.index)
        w = pd.Series(0.0, index=row.index)
        w.loc[top.index] = weights
        return w
    return scores.apply(_row, axis=1)


def continuous_above_median(scores: pd.DataFrame) -> pd.DataFrame:
    def _row(row):
        valid = _apply_pit_filter(row).dropna()
        if len(valid) < 10:
            return pd.Series(0.0, index=row.index)
        med = valid.median()
        pos = (valid - med).clip(lower=0)
        total = pos.sum()
        if total <= 0:
            return pd.Series(0.0, index=row.index)
        w_vals = pos / total
        w = pd.Series(0.0, index=row.index)
        w.loc[valid.index] = w_vals
        return w
    return scores.apply(_row, axis=1)


# ---------- Rebalance-frequency scheduler -------------------------------


def rebalance(
    scores_daily: pd.DataFrame,
    freq: str,
    weight_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Compute weights on each rebalance date, forward-fill to daily.

    `freq`: pandas offset alias — 'ME' for month-end, 'W-FRI' for weekly
    Friday.
    """
    per_period = scores_daily.groupby(pd.Grouper(freq=freq)).last()
    weights_period = weight_fn(per_period)
    return weights_period.reindex(scores_daily.index, method="ffill").shift(1)


# ---------- Backtest ---------------------------------------------------


def backtest_config(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    dev_dates: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    daily_r = prices.pct_change(fill_method=None)
    gross = (weights * daily_r).sum(axis=1, skipna=True)
    first_active = weights.notna().any(axis=1).idxmax() if weights.notna().any().any() else None
    if first_active is not None:
        gross = gross.loc[gross.index >= first_active]
    turnover = turnover_from_weights(weights.dropna(how="all"))
    turnover = turnover.reindex(gross.index).fillna(0.0)
    net = apply_costs(gross, turnover)
    mask = gross.index.isin(dev_dates)
    return gross.loc[mask], net.loc[mask], turnover.loc[mask]


# ---------- A3 predictions cache ---------------------------------------


def load_or_generate_a3_predictions(ctx: dict) -> pd.Series:
    if PREDS_CACHE.exists():
        print(f"Loading cached A3 predictions from {PREDS_CACHE.name}")
        df = pd.read_parquet(PREDS_CACHE)
        return df["prediction"]

    print("Generating A3 LGBM OOS predictions via walk-forward CV (~40s) ...")
    features = load_or_build_feature_matrix(
        ctx["prices"], ctx["volume"],
        market_prices=ctx["market_prices"],
        sector_map=ctx["sector_map"],
        d_per_ticker=ctx["d_map"],
        include_sector_neutral=True,
        feature_names=PHASE_3_FULL_FEATURES,
    )
    features = add_noise_feature(features, seed=NOISE_SEED)

    result = walk_forward_train_eval(
        features, ctx["target"], ctx["dev_dates"],
        train_fn=lambda X, y: train_lgbm(X, y),
        n_folds=N_FOLDS,
        forward_horizon=TARGET_HORIZON,
        embargo=TARGET_HORIZON,
        label="phase4_a0_a3_lgbm_preds",
        importance_attr="feature_importances_",
    )

    PREDS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    result.val_predictions.to_frame("prediction").to_parquet(PREDS_CACHE)
    return result.val_predictions


def _load_context() -> dict:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()
    spy_df = get_ohlcv(["SPY"], start, end)
    market_prices = spy_df.pivot(index="date", columns="ticker", values="close")["SPY"]

    d_map = json.loads((CONFIGS_DIR / "frac_diff_d.json").read_text())["d_per_ticker"]
    sector_map = load_sector_map()

    pit = pit_membership_matrix(prices.index, list(prices.columns))
    targets_df = load_or_build_targets(prices, pit_membership=pit)
    target = targets_df[f"target_h{TARGET_HORIZON}"]

    split = make_split(prices.index)
    dev_dates = prices.index[np.concatenate([split.train, split.val])]

    return {
        "prices": prices, "volume": volume, "market_prices": market_prices,
        "d_map": d_map, "sector_map": sector_map, "pit": pit,
        "target": target, "dev_dates": dev_dates,
        "start": start, "end": end, "tickers": tickers,
    }


def run() -> dict:
    ctx = _load_context()
    preds = load_or_generate_a3_predictions(ctx)
    preds_wide = preds.unstack("ticker")

    prices = ctx["prices"]
    dev_dates = ctx["dev_dates"]

    print("=" * 78)
    print("Phase 4.0 — IC → Sharpe attribution")
    print(f"  Signal: A3 LGBM OOS predictions ({len(preds):,} obs)")
    print(f"  Dev window: {dev_dates.min().date()} → {dev_dates.max().date()}")
    print(f"  Cost model: 8bps of gross turnover")
    print("=" * 78)

    configs = [
        ("top10_EW_monthly",           "ME",    lambda s: top_pct_equal_weight(s, 0.10)),
        ("top10_EW_weekly",            "W-FRI", lambda s: top_pct_equal_weight(s, 0.10)),
        ("top30_EW_monthly",           "ME",    lambda s: top_pct_equal_weight(s, 0.30)),
        ("top10_predweight_monthly",   "ME",    lambda s: top_pct_pred_weighted(s, 0.10)),
        ("continuous_predweight_monthly", "ME", lambda s: continuous_above_median(s)),
        ("continuous_predweight_weekly", "W-FRI", lambda s: continuous_above_median(s)),
    ]

    results = {}
    for name, freq, weight_fn in configs:
        print(f"\n  → {name} ...", end=" ", flush=True)
        weights = rebalance(preds_wide, freq=freq, weight_fn=weight_fn)
        gross, net, turnover = backtest_config(weights, prices, dev_dates)

        sr = sharpe(net)
        sr_bs = block_bootstrap_sharpe(net, n_iters=BOOTSTRAP_N, block_len=5)
        mdd = max_drawdown(net)
        ann_ret = (1 + net).prod() ** (252 / len(net)) - 1
        ann_vol = net.std(ddof=1) * np.sqrt(252)

        results[name] = {
            "sharpe": float(sr),
            "sharpe_ci": [sr_bs.ci_low, sr_bs.ci_high],
            "ann_return": float(ann_ret),
            "ann_vol": float(ann_vol),
            "mdd": float(mdd),
            "mean_turnover": float(turnover.mean()),
        }
        print(f"Sharpe={sr:+.2f} [{sr_bs.ci_low:+.2f}, {sr_bs.ci_high:+.2f}]  "
              f"MDD={mdd:.1%}  turn={turnover.mean():.3f}")

    print("\n" + "=" * 78)
    print("Summary table (Sharpe with 95% block-bootstrap CI)")
    print("=" * 78)
    header = f"{'Config':<38s} {'Sharpe':>7s} {'CI_low':>7s} {'CI_high':>7s} {'MDD':>6s} {'Turn':>6s}"
    print(header)
    for name, r in results.items():
        print(f"{name:<38s} {r['sharpe']:+7.2f} {r['sharpe_ci'][0]:+7.2f} "
              f"{r['sharpe_ci'][1]:+7.2f} {r['mdd']*100:5.1f}% {r['mean_turnover']:6.3f}")

    # Save payload
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase4_attribution.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nResults saved to {out_path.name}")

    return results


if __name__ == "__main__":
    run()
