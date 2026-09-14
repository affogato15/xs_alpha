"""Phase 3 ablation series: incremental feature-family experiments.

Runs four steps in sequence, both for ridge and LightGBM, on the same
walk-forward CV / PIT universe / target horizon / cost model as Phase 2:

    A0  Phase 2 baseline (13 raw × 3 = 40 features)
    A1  + momentum_12_1, rolling_beta_60, idio_vol_60   (16 raw × 3 = 49)
    A2  A1 with sector-neutral transforms               (16 raw × 5 = 81)
    A3  + frac_diff_log_price_calibrated                (17 raw × 5 = 86)

Each (step, model) combination is logged as a TrialRecord for later DSR
n_trials input. Delta metrics vs A0 and vs the naive `momentum_12_1`
benchmark use paired block-bootstrap CI so improvements can be tested
for statistical significance rather than accepted on point estimate.

Placebo strategy test runs at n_iters=200 (research-grade) on the A3
LightGBM configuration only — that's the phase's headline claim.

Locked-test not read.

Usage: ``uv run python scripts/ablation_phase3.py``
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.trials import TrialRecord, log_trial
from src.benchmarks import build_suite, long_to_wide_close
from src.costs import apply_costs, turnover_from_weights
from src.data.ohlcv import get_ohlcv
from src.features.build import (
    PHASE_2_FEATURES,
    PHASE_3_FACTOR_FEATURES,
    PHASE_3_FULL_FEATURES,
    feature_spec_hash,
    load_or_build_feature_matrix,
)
from src.features.targets import (
    TARGET_HORIZON,
    load_or_build_targets,
    pit_membership_matrix,
)
from src.leakage.checks import NOISE_COLUMN, add_noise_feature
from src.metrics.bootstrap import (
    block_bootstrap_delta_ic,
    block_bootstrap_delta_sharpe,
    block_bootstrap_ic,
    block_bootstrap_sharpe,
)
from src.metrics.placebo import placebo_strategy_test
from src.metrics.portfolio import max_drawdown, sharpe
from src.models.lightgbm_regression import train_lgbm
from src.models.ridge import train_ridge
from src.models.wfcv import walk_forward_train_eval
from src.settings import CONFIGS_DIR
from src.universe.pit import get_universe, universe_union
from src.universe.sectors import load_sector_map
from src.validation.splits import make_split

N_FOLDS = 5
TOP_FRAC = 0.1
NOISE_SEED = 42
BOOTSTRAP_N = 2000
PLACEBO_N_LGBM = 200
PLACEBO_LGBM_ROUNDS = 50

STEPS = {
    "A0_base":       {"features": PHASE_2_FEATURES,        "sector_neutral": False},
    "A1_factors":    {"features": PHASE_3_FACTOR_FEATURES, "sector_neutral": False},
    "A2_sector":     {"features": PHASE_3_FACTOR_FEATURES, "sector_neutral": True},
    "A3_full":       {"features": PHASE_3_FULL_FEATURES,   "sector_neutral": True},
}


def _monthly_top_decile_weights_pit(
    prices: pd.DataFrame, score: pd.DataFrame, top_frac: float
) -> pd.DataFrame:
    monthly = score.groupby(pd.Grouper(freq="ME")).last()

    def _row(row: pd.Series) -> pd.Series:
        pit = set(get_universe(row.name.date()))
        valid = row.dropna()
        valid = valid[valid.index.isin(pit)]
        if len(valid) == 0:
            return pd.Series(0.0, index=row.index)
        k = max(1, int(len(valid) * top_frac))
        top = valid.nlargest(k)
        w = pd.Series(0.0, index=row.index)
        w.loc[top.index] = 1.0 / len(top)
        return w

    monthly_w = monthly.apply(_row, axis=1)
    return monthly_w.reindex(prices.index, method="ffill").shift(1)


def _portfolio_from_preds(
    val_predictions: pd.Series, prices: pd.DataFrame, dev_dates: pd.DatetimeIndex
) -> tuple[pd.Series, pd.Series]:
    score_wide = val_predictions.unstack("ticker")
    weights = _monthly_top_decile_weights_pit(prices, score_wide, TOP_FRAC)
    daily_r = prices.pct_change(fill_method=None)
    gross = (weights * daily_r).sum(axis=1, skipna=True)
    first_active = weights.notna().any(axis=1).idxmax() if weights.notna().any().any() else None
    if first_active is not None:
        gross = gross.loc[gross.index >= first_active]
    turnover = turnover_from_weights(weights.dropna(how="all"))
    turnover = turnover.reindex(gross.index).fillna(0.0)
    net = apply_costs(gross, turnover)
    mask = gross.index.isin(dev_dates)
    return gross.loc[mask], net.loc[mask]


def _load_context() -> dict[str, Any]:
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


def _run_step(
    step_name: str, step_config: dict, ctx: dict, snapshot_benchmarks: dict[str, pd.Series]
) -> dict[str, Any]:
    features = load_or_build_feature_matrix(
        ctx["prices"], ctx["volume"],
        market_prices=ctx["market_prices"],
        sector_map=ctx["sector_map"],
        d_per_ticker=ctx["d_map"],
        include_sector_neutral=step_config["sector_neutral"],
        feature_names=step_config["features"],
    )
    features = add_noise_feature(features, seed=NOISE_SEED)

    outputs: dict[str, Any] = {}
    for model_name, train_fn, importance_attr in [
        ("ridge", lambda X, y: train_ridge(X, y), "coef_"),
        ("lgbm",  lambda X, y: train_lgbm(X, y),  "feature_importances_"),
    ]:
        t0 = time.time()
        result = walk_forward_train_eval(
            features, ctx["target"], ctx["dev_dates"],
            train_fn=train_fn,
            n_folds=N_FOLDS,
            forward_horizon=TARGET_HORIZON,
            embargo=TARGET_HORIZON,
            label=f"phase3_{step_name}_{model_name}",
            importance_attr=importance_attr,
        )
        gross, net = _portfolio_from_preds(result.val_predictions, ctx["prices"], ctx["dev_dates"])
        elapsed = time.time() - t0

        # Bootstrap CI on IC and Sharpe (unpaired standalone)
        ic_bs = block_bootstrap_ic(
            result.val_predictions,
            ctx["target"].loc[result.val_predictions.index],
            n_iters=BOOTSTRAP_N,
        )
        sharpe_bs = block_bootstrap_sharpe(net, n_iters=BOOTSTRAP_N, block_len=5)

        outputs[model_name] = {
            "val_predictions": result.val_predictions,
            "net_returns": net,
            "gross_returns": gross,
            "aggregate_ic": result.aggregate_ic_mean,
            "aggregate_ic_tstat": result.aggregate_ic_tstat,
            "per_fold_ic": result.per_fold_ic_mean,
            "ic_ci": (ic_bs.ci_low, ic_bs.ci_high),
            "net_sharpe": float(sharpe(net)),
            "sharpe_ci": (sharpe_bs.ci_low, sharpe_bs.ci_high),
            "net_mdd": float(max_drawdown(net)),
            "elapsed_sec": elapsed,
            "importance": result.mean_importance,
            "n_features": features.shape[1],
        }

        # Log a TrialRecord
        record = TrialRecord(
            trial_id=f"phase3_{step_name}_{model_name}",
            phase="phase_3_ablation",
            target_definition=f"forward_h{TARGET_HORIZON}_excess_pit",
            horizon=TARGET_HORIZON,
            feature_set_hash=feature_spec_hash(
                include_sector_neutral=step_config["sector_neutral"],
                sector_map=ctx["sector_map"],
                d_per_ticker=ctx["d_map"],
                feature_names=step_config["features"],
            ),
            model=model_name,
            model_params={"features": step_config["features"],
                          "sector_neutral": step_config["sector_neutral"]},
            portfolio_rule="top_decile_monthly_8bps",
            primary_metric={
                "aggregate_ic": outputs[model_name]["aggregate_ic"],
                "ic_ci": list(outputs[model_name]["ic_ci"]),
                "net_sharpe": outputs[model_name]["net_sharpe"],
                "sharpe_ci": list(outputs[model_name]["sharpe_ci"]),
            },
            secondary_metrics={
                "net_mdd": outputs[model_name]["net_mdd"],
                "aggregate_ic_tstat": outputs[model_name]["aggregate_ic_tstat"],
                "n_features": outputs[model_name]["n_features"],
                "elapsed_sec": elapsed,
            },
            reason_for_next_trial=f"phase 3 ablation step {step_name}",
        )
        log_trial(record)

    return outputs


def _delta_row(
    step_out: dict, baseline_out: dict, target: pd.Series
) -> dict[str, tuple[float, float, float]]:
    """Delta IC and Delta Sharpe vs baseline (paired bootstrap)."""
    d_ic = block_bootstrap_delta_ic(
        step_out["val_predictions"], baseline_out["val_predictions"], target,
        n_iters=BOOTSTRAP_N, block_len=5,
    )
    d_sh = block_bootstrap_delta_sharpe(
        step_out["net_returns"], baseline_out["net_returns"],
        n_iters=BOOTSTRAP_N, block_len=5,
    )
    return {
        "delta_ic": (d_ic.mean, d_ic.ci_low, d_ic.ci_high),
        "delta_sharpe": (d_sh.mean, d_sh.ci_low, d_sh.ci_high),
    }


def _delta_vs_benchmark(
    step_returns: pd.Series, benchmark_returns: pd.Series
) -> tuple[float, float, float]:
    """Paired delta Sharpe vs a benchmark return series."""
    d = block_bootstrap_delta_sharpe(
        step_returns, benchmark_returns, n_iters=BOOTSTRAP_N, block_len=5,
    )
    return (d.mean, d.ci_low, d.ci_high)


def _fmt_ci(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def run(verbose: bool = True) -> dict[str, Any]:
    def say(msg: str = "") -> None:
        if verbose:
            print(msg)

    ctx = _load_context()

    say("=" * 78)
    say(f"Phase 3 ablation series")
    say(f"  Universe: {len(ctx['tickers'])} tickers, PIT-restricted per date")
    say(f"  Dev window: {ctx['dev_dates'].min().date()} → {ctx['dev_dates'].max().date()}")
    say(f"  TARGET_HORIZON = {TARGET_HORIZON}, {N_FOLDS} folds, 8-bps costs")
    say("=" * 78)

    say("\nBuilding benchmark suite (SPY, EW, momentum, low_vol, blend) ...")
    snapshot_tickers = get_universe(date.today())
    suite = build_suite(snapshot_tickers, ctx["start"], ctx["end"])
    benchmarks_dev = {name: s.loc[s.index.isin(ctx["dev_dates"])] for name, s in suite.items()}

    step_results: dict[str, dict] = {}
    for step_name, step_config in STEPS.items():
        say(f"\n--- Running {step_name} (features={len(step_config['features'])}, "
            f"sector_neutral={step_config['sector_neutral']}) ---")
        step_results[step_name] = _run_step(step_name, step_config, ctx, benchmarks_dev)
        for m in ["ridge", "lgbm"]:
            r = step_results[step_name][m]
            say(f"  {m:5s}: IC={r['aggregate_ic']:+.4f} "
                f"[{r['ic_ci'][0]:+.4f}, {r['ic_ci'][1]:+.4f}] "
                f"Sharpe={r['net_sharpe']:+.2f} "
                f"[{r['sharpe_ci'][0]:+.2f}, {r['sharpe_ci'][1]:+.2f}] "
                f"MDD={r['net_mdd']:.2%}  ({r['elapsed_sec']:.0f}s)")

    # ---- Delta vs A0 ----
    say("\n=== Delta metrics vs A0_base (paired bootstrap) ===")
    baseline_ridge = step_results["A0_base"]["ridge"]
    baseline_lgbm = step_results["A0_base"]["lgbm"]

    deltas_vs_a0: dict[str, dict] = {}
    for step_name in ["A1_factors", "A2_sector", "A3_full"]:
        deltas_vs_a0[step_name] = {}
        for m, baseline in [("ridge", baseline_ridge), ("lgbm", baseline_lgbm)]:
            deltas_vs_a0[step_name][m] = _delta_row(
                step_results[step_name][m], baseline, ctx["target"]
            )
        r = deltas_vs_a0[step_name]
        say(f"  {step_name}:")
        for m in ["ridge", "lgbm"]:
            dic = r[m]["delta_ic"]
            dsh = r[m]["delta_sharpe"]
            say(f"    {m:5s}  ΔIC={_fmt_ci(*dic, 4)}  ΔSharpe={_fmt_ci(*dsh, 2)}")

    # ---- Delta vs momentum_12_1 benchmark ----
    say("\n=== Delta Sharpe vs momentum_12_1 benchmark (economic-value gate) ===")
    mom_bench = benchmarks_dev["momentum_12_1"]
    deltas_vs_mom: dict[str, dict] = {}
    for step_name, step_out in step_results.items():
        deltas_vs_mom[step_name] = {}
        for m in ["ridge", "lgbm"]:
            deltas_vs_mom[step_name][m] = _delta_vs_benchmark(step_out[m]["net_returns"], mom_bench)
        r = deltas_vs_mom[step_name]
        say(f"  {step_name}:")
        for m in ["ridge", "lgbm"]:
            say(f"    {m:5s}  ΔSharpe vs mom_12_1 = {_fmt_ci(*r[m], 2)}")

    # ---- Placebo on A3 LightGBM ----
    say("\n=== Placebo test on A3 LightGBM (n_iters=200) ===")
    features_a3 = load_or_build_feature_matrix(
        ctx["prices"], ctx["volume"],
        market_prices=ctx["market_prices"],
        sector_map=ctx["sector_map"],
        d_per_ticker=ctx["d_map"],
        include_sector_neutral=True,
        feature_names=PHASE_3_FULL_FEATURES,
    )
    features_a3 = add_noise_feature(features_a3, seed=NOISE_SEED)
    dev_cut = int(len(ctx["dev_dates"]) * 0.8)
    train_dates = ctx["dev_dates"][:dev_cut]
    val_dates = ctx["dev_dates"][dev_cut:]
    joined = features_a3.join(ctx["target"].rename("__t__"), how="inner").dropna()
    X_tr = joined.loc[joined.index.get_level_values("date").isin(train_dates)]
    X_va = joined.loc[joined.index.get_level_values("date").isin(val_dates)]
    y_tr = X_tr["__t__"]
    y_va = X_va["__t__"]
    X_tr = X_tr.drop(columns=["__t__"])
    X_va = X_va.drop(columns=["__t__"])
    say(f"  train n={len(X_tr):,}, val n={len(X_va):,}, n_features={X_tr.shape[1]}")

    t0 = time.time()
    placebo = placebo_strategy_test(
        lambda X, y: train_lgbm(X, y, num_boost_round=PLACEBO_LGBM_ROUNDS),
        X_tr, y_tr, X_va, y_va,
        n_iters=PLACEBO_N_LGBM,
    )
    say(f"  real IC     = {placebo.real:+.4f}")
    say(f"  percentile  = {placebo.percentile:.1%}")
    say(f"  p-value     = {placebo.p_value:.3f}")
    say(f"  ({PLACEBO_N_LGBM} iters, {time.time()-t0:.0f}s)")

    # ---- Save payload for phase3_results.md ----
    payload = {
        "steps": {
            name: {
                m: {
                    "aggregate_ic": step_results[name][m]["aggregate_ic"],
                    "ic_ci": list(step_results[name][m]["ic_ci"]),
                    "net_sharpe": step_results[name][m]["net_sharpe"],
                    "sharpe_ci": list(step_results[name][m]["sharpe_ci"]),
                    "net_mdd": step_results[name][m]["net_mdd"],
                    "n_features": step_results[name][m]["n_features"],
                }
                for m in ["ridge", "lgbm"]
            }
            for name in STEPS
        },
        "deltas_vs_a0": {
            step: {m: {"delta_ic": list(v["delta_ic"]),
                       "delta_sharpe": list(v["delta_sharpe"])}
                   for m, v in models.items()}
            for step, models in deltas_vs_a0.items()
        },
        "deltas_vs_momentum": {
            step: {m: list(v) for m, v in models.items()}
            for step, models in deltas_vs_mom.items()
        },
        "placebo_a3_lgbm": {
            "real_ic": placebo.real,
            "percentile": placebo.percentile,
            "p_value": placebo.p_value,
            "n_iters": PLACEBO_N_LGBM,
        },
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase3_ablation.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    say(f"\nResults saved to {out_path.name}")
    return payload


if __name__ == "__main__":
    run()
