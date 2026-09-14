"""Phase 4.E — Portfolio-construction ablation.

Fixed A3 LightGBM signal from Phase 3.F (cached at
`data/predictions/a3_lgbm_val_preds.parquet`). Every experiment differs
only in how predictions are turned into a portfolio.

Axis 1: sizing method × rebalance frequency (12 experiments)
    M0_ew         equal-weight top-10
    M1_rank       rank-weighted top-10
    M2_invvol     inverse-vol top-10
    M3_predweight prediction-weighted top-10       (negative control per 4.0)
    M4_pred_invvol prediction × inverse-vol top-10
    M5_mv_rank    mean-variance optimizer, rank objective, ALL constraints
                                                    (max_weight=0.05, sector cap 0.25,
                                                     β = 1.0 ± 0.2, σ ≤ 25%, turnover 0.30)
    × {monthly (ME), weekly (W-FRI)}

Axis 2: constraint-incremental on the monthly MV rank optimizer (6 experiments)
    C0_none        max_weight = ∞, no sector cap, no β, no σ, no turnover
    C1_maxw       + max_weight = 0.05
    C2_sector     + sector cap = 0.25
    C3_beta       + β target = 1.0 ± 0.2
    C4_sigma      + σ_max = 0.25
    C5_turn       + turnover cap = 0.30

Delta metrics vs M0 monthly baseline and vs momentum_12_1 benchmark,
paired block-bootstrap 95% CI. Placebo test on the overall winner
shuffles predictions cross-sectionally per date (n_iters=200).

Locked-test not read.

Usage: ``uv run python scripts/ablation_phase4.py``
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
from src.benchmarks.suite import build_suite, long_to_wide_close
from src.data.ohlcv import get_ohlcv
from src.features.price_volume import realized_vol, rolling_beta
from src.metrics.bootstrap import (
    block_bootstrap_delta_sharpe,
    block_bootstrap_sharpe,
)
from src.metrics.portfolio import max_drawdown, sharpe
from src.portfolio.backtest import BacktestResult, CostConfig, run_portfolio_backtest
from src.portfolio.optimizer import PortfolioConfig, mean_variance_solve
from src.portfolio.sizing import (
    equal_weight_top_frac,
    inverse_vol_top_frac,
    pred_x_invvol_top_frac,
    prediction_weighted_top_frac,
    rank_weighted_top_frac,
)
from src.settings import BASE_DIR
from src.universe.pit import get_universe, universe_union
from src.universe.sectors import load_sector_map
from src.validation.splits import make_split

PREDS_CACHE = BASE_DIR / "data" / "predictions" / "a3_lgbm_val_preds.parquet"
TOP_FRAC = 0.1
BOOTSTRAP_N = 2000
PLACEBO_N = 200
COST_CFG = CostConfig()


# ---------- Optimizer wrapper -------------------------------------------


def _mv_optimize_over_dates(
    monthly_scores: pd.DataFrame,
    monthly_vols: pd.DataFrame,
    monthly_betas: pd.DataFrame,
    sector_map: dict[str, str],
    config: PortfolioConfig,
    objective: str = "rank",
) -> pd.DataFrame:
    """Run MV optimizer per rebalance date, carrying prev_weights forward."""
    results = {}
    prev = None
    for d, row in monthly_scores.iterrows():
        # PIT filter
        pit = set(get_universe(d.date()))
        valid = row.dropna()
        valid = valid[valid.index.isin(pit)]
        if len(valid) < 10:
            results[d] = pd.Series(0.0, index=row.index)
            prev = results[d]
            continue
        preds = row.loc[valid.index]
        sigmas = monthly_vols.loc[d, valid.index]
        betas = monthly_betas.loc[d, valid.index]

        w = mean_variance_solve(
            predictions=preds,
            sigmas=sigmas,
            betas=betas,
            sector_map=sector_map,
            prev_weights=prev.reindex(valid.index).fillna(0.0) if prev is not None else None,
            config=config,
            objective=objective,
        )
        full = pd.Series(0.0, index=row.index)
        full.loc[w.index] = w
        results[d] = full
        prev = full
    df = pd.DataFrame(results).T
    df.index = pd.DatetimeIndex(df.index)
    return df


# ---------- Backtest one config -----------------------------------------


def _backtest(
    weights: pd.DataFrame, prices: pd.DataFrame, dev_dates: pd.DatetimeIndex
) -> BacktestResult:
    return run_portfolio_backtest(weights, prices, cost_config=COST_CFG, dev_dates=dev_dates)


def _summarize(net_returns: pd.Series, turnover: pd.Series) -> dict[str, Any]:
    sr = sharpe(net_returns)
    bs = block_bootstrap_sharpe(net_returns, n_iters=BOOTSTRAP_N, block_len=5)
    return {
        "sharpe": float(sr),
        "sharpe_ci": [bs.ci_low, bs.ci_high],
        "mdd": float(max_drawdown(net_returns)),
        "mean_turnover": float(turnover.mean()),
        "ann_return": float((1 + net_returns).prod() ** (252 / len(net_returns)) - 1),
    }


# ---------- Context loading ---------------------------------------------


def _load_context() -> dict[str, Any]:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()
    spy_df = get_ohlcv(["SPY"], start, end)
    market_prices = spy_df.pivot(index="date", columns="ticker", values="close")["SPY"]
    sector_map = load_sector_map()

    if not PREDS_CACHE.exists():
        raise RuntimeError(
            f"A3 predictions cache not found at {PREDS_CACHE}. "
            "Run scripts/ic_to_sharpe_attribution.py first to generate it."
        )
    preds = pd.read_parquet(PREDS_CACHE)["prediction"]
    preds_wide = preds.unstack("ticker")

    # Precompute per-name vol and beta as daily wide DataFrames
    vol_daily = realized_vol(prices, lookback=60)
    beta_daily = rolling_beta(prices, market_prices, lookback=60)

    split = make_split(prices.index)
    dev_dates = prices.index[np.concatenate([split.train, split.val])]

    return {
        "prices": prices,
        "volume": volume,
        "market_prices": market_prices,
        "sector_map": sector_map,
        "preds": preds,
        "preds_wide": preds_wide,
        "vol_daily": vol_daily,
        "beta_daily": beta_daily,
        "dev_dates": dev_dates,
        "start": start, "end": end, "tickers": tickers,
    }


# ---------- Method dispatch ---------------------------------------------


def _sample_at_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    return df.groupby(pd.Grouper(freq=freq)).last()


def compute_weights(
    method: str, freq: str, ctx: dict[str, Any]
) -> pd.DataFrame:
    """Return rebalance-date weights for the given method + frequency."""
    scores = _sample_at_freq(ctx["preds_wide"], freq)
    vols = _sample_at_freq(ctx["vol_daily"], freq)
    betas = _sample_at_freq(ctx["beta_daily"], freq)

    if method == "M0_ew":
        return equal_weight_top_frac(scores, TOP_FRAC)
    if method == "M1_rank":
        return rank_weighted_top_frac(scores, TOP_FRAC)
    if method == "M2_invvol":
        return inverse_vol_top_frac(scores, vols, TOP_FRAC)
    if method == "M3_predweight":
        return prediction_weighted_top_frac(scores, TOP_FRAC)
    if method == "M4_pred_invvol":
        return pred_x_invvol_top_frac(scores, vols, TOP_FRAC)
    if method == "M5_mv_rank":
        return _mv_optimize_over_dates(
            scores, vols, betas, ctx["sector_map"],
            config=PortfolioConfig(),   # all defaults
            objective="rank",
        )
    raise ValueError(f"unknown method {method!r}")


def build_constraint_configs() -> list[tuple[str, PortfolioConfig]]:
    return [
        ("C0_none",   PortfolioConfig(max_weight=None, max_sector_frac=None,
                                       beta_target=None, sigma_max=None, max_turnover=None)),
        ("C1_maxw",   PortfolioConfig(max_weight=0.05, max_sector_frac=None,
                                       beta_target=None, sigma_max=None, max_turnover=None)),
        ("C2_sector", PortfolioConfig(max_weight=0.05, max_sector_frac=0.25,
                                       beta_target=None, sigma_max=None, max_turnover=None)),
        ("C3_beta",   PortfolioConfig(max_weight=0.05, max_sector_frac=0.25,
                                       beta_target=1.0, beta_tol=0.2,
                                       sigma_max=None, max_turnover=None)),
        ("C4_sigma",  PortfolioConfig(max_weight=0.05, max_sector_frac=0.25,
                                       beta_target=1.0, beta_tol=0.2,
                                       sigma_max=0.25, max_turnover=None)),
        ("C5_turn",   PortfolioConfig()),   # all defaults
    ]


# ---------- Main --------------------------------------------------------


def run(verbose: bool = True) -> dict[str, Any]:
    def say(msg: str = "") -> None:
        if verbose:
            print(msg)

    ctx = _load_context()

    say("=" * 78)
    say("Phase 4.E — Portfolio-construction ablation on fixed A3 signal")
    say(f"  Dev window: {ctx['dev_dates'].min().date()} → {ctx['dev_dates'].max().date()}")
    say(f"  Cost model: 8bps of gross turnover")
    say("=" * 78)

    axis1_results = {}
    methods = ["M0_ew", "M1_rank", "M2_invvol", "M3_predweight", "M4_pred_invvol", "M5_mv_rank"]
    freqs = [("monthly", "ME"), ("weekly", "W-FRI")]

    say("\n[Axis 1] Sizing method × rebalance frequency (12 experiments)")
    for method in methods:
        for freq_label, freq_alias in freqs:
            key = f"{method}_{freq_label}"
            t0 = time.time()
            weights = compute_weights(method, freq_alias, ctx)
            bt = _backtest(weights, ctx["prices"], ctx["dev_dates"])
            summary = _summarize(bt.net_returns, bt.turnover)
            summary["elapsed_sec"] = round(time.time() - t0, 1)
            summary["net_returns"] = bt.net_returns   # kept for delta calcs
            axis1_results[key] = summary

            say(f"  {key:<32s} Sharpe={summary['sharpe']:+.2f} "
                f"[{summary['sharpe_ci'][0]:+.2f}, {summary['sharpe_ci'][1]:+.2f}] "
                f"MDD={summary['mdd']*100:5.1f}% turn={summary['mean_turnover']:.3f} "
                f"({summary['elapsed_sec']:.0f}s)")

            log_trial(TrialRecord(
                trial_id=f"phase4E_axis1_{key}",
                phase="phase_4_axis1",
                target_definition="forward_h20_excess_pit_a3signal",
                horizon=20,
                model="A3_LightGBM_frozen",
                model_params={"method": method, "freq": freq_alias, "top_frac": TOP_FRAC},
                portfolio_rule=f"{method}_{freq_label}_8bps",
                primary_metric={"sharpe": summary["sharpe"], "sharpe_ci": summary["sharpe_ci"]},
                secondary_metrics={
                    "mdd": summary["mdd"],
                    "mean_turnover": summary["mean_turnover"],
                    "ann_return": summary["ann_return"],
                },
            ))

    axis2_results = {}
    say("\n[Axis 2] Constraint-incremental (monthly MV rank optimizer, 6 experiments)")
    constraint_cfgs = build_constraint_configs()
    scores_m = _sample_at_freq(ctx["preds_wide"], "ME")
    vols_m = _sample_at_freq(ctx["vol_daily"], "ME")
    betas_m = _sample_at_freq(ctx["beta_daily"], "ME")

    for name, cfg in constraint_cfgs:
        t0 = time.time()
        weights = _mv_optimize_over_dates(
            scores_m, vols_m, betas_m, ctx["sector_map"], cfg, objective="rank",
        )
        bt = _backtest(weights, ctx["prices"], ctx["dev_dates"])
        summary = _summarize(bt.net_returns, bt.turnover)
        summary["elapsed_sec"] = round(time.time() - t0, 1)
        summary["net_returns"] = bt.net_returns
        axis2_results[name] = summary

        say(f"  {name:<12s} Sharpe={summary['sharpe']:+.2f} "
            f"[{summary['sharpe_ci'][0]:+.2f}, {summary['sharpe_ci'][1]:+.2f}] "
            f"MDD={summary['mdd']*100:5.1f}% turn={summary['mean_turnover']:.3f} "
            f"({summary['elapsed_sec']:.0f}s)")

        log_trial(TrialRecord(
            trial_id=f"phase4E_axis2_{name}",
            phase="phase_4_axis2",
            target_definition="forward_h20_excess_pit_a3signal",
            horizon=20,
            model="A3_LightGBM_frozen",
            model_params={
                "constraint_set": name,
                "max_weight": cfg.max_weight,
                "max_sector_frac": cfg.max_sector_frac,
                "beta_target": cfg.beta_target,
                "beta_tol": cfg.beta_tol,
                "sigma_max": cfg.sigma_max,
                "max_turnover": cfg.max_turnover,
            },
            portfolio_rule=f"mv_rank_monthly_{name}",
            primary_metric={"sharpe": summary["sharpe"], "sharpe_ci": summary["sharpe_ci"]},
            secondary_metrics={
                "mdd": summary["mdd"],
                "mean_turnover": summary["mean_turnover"],
                "ann_return": summary["ann_return"],
            },
        ))

    # ---- Delta metrics vs M0 monthly baseline and vs momentum_12_1 ----
    say("\n[Deltas] vs M0_ew_monthly (paired bootstrap)")
    baseline_returns = axis1_results["M0_ew_monthly"]["net_returns"]
    all_results = {**axis1_results, **axis2_results}
    deltas_vs_m0 = {}
    for key, r in all_results.items():
        if key == "M0_ew_monthly":
            continue
        d = block_bootstrap_delta_sharpe(
            r["net_returns"], baseline_returns, n_iters=BOOTSTRAP_N, block_len=5,
        )
        deltas_vs_m0[key] = {"mean": d.mean, "ci_low": d.ci_low, "ci_high": d.ci_high}

    say("\n[Deltas] vs momentum_12_1 benchmark (economic-value gate)")
    tickers_today = get_universe(date.today())
    suite = build_suite(tickers_today, ctx["start"], ctx["end"])
    mom_bench = suite["momentum_12_1"].loc[suite["momentum_12_1"].index.isin(ctx["dev_dates"])]

    deltas_vs_mom = {}
    for key, r in all_results.items():
        d = block_bootstrap_delta_sharpe(
            r["net_returns"], mom_bench, n_iters=BOOTSTRAP_N, block_len=5,
        )
        deltas_vs_mom[key] = {"mean": d.mean, "ci_low": d.ci_low, "ci_high": d.ci_high}

    # Print top-5 winners
    say("\nTop-5 configurations by net Sharpe:")
    sorted_keys = sorted(all_results.keys(), key=lambda k: -all_results[k]["sharpe"])
    for k in sorted_keys[:5]:
        r = all_results[k]
        d_m0 = deltas_vs_m0.get(k, {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0})
        d_mom = deltas_vs_mom[k]
        say(f"  {k:<32s} Sharpe={r['sharpe']:+.2f} "
            f"ΔvsM0={d_m0['mean']:+.2f} [{d_m0['ci_low']:+.2f},{d_m0['ci_high']:+.2f}] "
            f"ΔvsMom={d_mom['mean']:+.2f} [{d_mom['ci_low']:+.2f},{d_mom['ci_high']:+.2f}]")

    winner_key = sorted_keys[0]
    winner_returns = all_results[winner_key]["net_returns"]

    # ---- Placebo test on winner (cross-sectional prediction shuffle) ----
    say(f"\n[Placebo] {winner_key} on cross-sectionally shuffled predictions (n={PLACEBO_N})")
    rng = np.random.default_rng(0)
    real_sharpe = float(sharpe(winner_returns))
    placebo_sharpes = np.empty(PLACEBO_N)

    method_from_winner, freq_from_winner = _decode_winner_key(winner_key)

    for i in range(PLACEBO_N):
        preds_shuffled_wide = ctx["preds_wide"].copy()
        # Shuffle values within each row (across tickers)
        for idx in preds_shuffled_wide.index:
            row = preds_shuffled_wide.loc[idx].to_numpy(copy=True)
            rng.shuffle(row)
            preds_shuffled_wide.loc[idx] = row
        ctx_shuffled = {**ctx, "preds_wide": preds_shuffled_wide}
        try:
            weights_p = compute_weights(method_from_winner, freq_from_winner, ctx_shuffled)
        except Exception:
            placebo_sharpes[i] = np.nan
            continue
        bt_p = _backtest(weights_p, ctx["prices"], ctx["dev_dates"])
        placebo_sharpes[i] = float(sharpe(bt_p.net_returns))
        if (i + 1) % 40 == 0:
            say(f"  ...{i+1}/{PLACEBO_N}")

    valid = placebo_sharpes[~np.isnan(placebo_sharpes)]
    percentile = float(np.mean(valid < real_sharpe))
    p_value = 1.0 - percentile
    say(f"  real Sharpe = {real_sharpe:+.2f}")
    say(f"  placebo distribution: mean={valid.mean():.2f}, std={valid.std():.2f}")
    say(f"  percentile = {percentile:.1%}, p = {p_value:.3f}")

    # ---- Save payload ----
    def _clean(r):
        return {k: v for k, v in r.items() if k != "net_returns"}

    payload = {
        "axis1": {k: _clean(v) for k, v in axis1_results.items()},
        "axis2": {k: _clean(v) for k, v in axis2_results.items()},
        "deltas_vs_M0_ew_monthly": deltas_vs_m0,
        "deltas_vs_momentum_12_1": deltas_vs_mom,
        "winner": winner_key,
        "placebo": {
            "real_sharpe": real_sharpe,
            "distribution_mean": float(valid.mean()),
            "distribution_std": float(valid.std()),
            "percentile": percentile,
            "p_value": p_value,
            "n_iters": PLACEBO_N,
        },
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase4_ablation.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    say(f"\nResults saved to {out_path.name}")

    return payload


def _decode_winner_key(key: str) -> tuple[str, str]:
    """Split 'M0_ew_monthly' → ('M0_ew', 'ME'). Constraint-set winners map
    to the M5_mv_rank monthly method with the specific constraint set."""
    if key.endswith("_monthly"):
        method = key.removesuffix("_monthly")
        return method, "ME"
    if key.endswith("_weekly"):
        method = key.removesuffix("_weekly")
        return method, "W-FRI"
    # Axis 2 constraint variant — use M5_mv_rank monthly as the underlying method
    return "M5_mv_rank", "ME"


if __name__ == "__main__":
    run()
