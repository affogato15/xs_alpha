"""Phase 4.F — Long-short exploration.

Replicates the Phase 4.E winner but adds a short bottom-decile leg,
running dollar-neutral (100% long / 100% short = 200% gross). Accounts
for the additional borrow fee assumption (15 bps annualised) on the
short book.

Following ROADMAP: shorting has real-world frictions (borrow
availability, borrow fees, short-squeeze risk, asymmetric transaction
costs, operational complexity). Trading 212, our target broker, is
long-only in retail, so this is an analytical exercise — a real-world
version would use a broker that supports shorts.

Fixed A3 LightGBM signal from Phase 3.F. Uses the 4.E winner's sizing
method for both legs.

Locked-test not read.

Usage: ``uv run python scripts/long_short_phase4.py``
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.trials import TrialRecord, log_trial
from src.data.ohlcv import get_ohlcv
from src.benchmarks.suite import long_to_wide_close
from src.features.price_volume import realized_vol, rolling_beta
from src.metrics.bootstrap import block_bootstrap_delta_sharpe, block_bootstrap_sharpe
from src.metrics.portfolio import max_drawdown, sharpe
from src.portfolio.backtest import BacktestResult, CostConfig, run_portfolio_backtest
from src.portfolio.sizing import (
    equal_weight_top_frac,
    inverse_vol_top_frac,
    pred_x_invvol_top_frac,
    prediction_weighted_top_frac,
    rank_weighted_top_frac,
)
from src.settings import BASE_DIR
from src.universe.pit import universe_union
from src.validation.splits import make_split

PREDS_CACHE = BASE_DIR / "data" / "predictions" / "a3_lgbm_val_preds.parquet"
TOP_FRAC = 0.1
BORROW_FEE_BPS_ANNUAL = 15.0   # per phase4.md plan
BOOTSTRAP_N = 2000

# Winner method + freq will be filled in from phase4_ablation.json after 4.E
# completes. Fallback: M1_rank monthly (a robust guess based on 4.0 findings).
DEFAULT_WINNER_METHOD = "M1_rank"
DEFAULT_WINNER_FREQ = "ME"


def _load_winner() -> tuple[str, str]:
    """Pick winner from phase4_ablation.json if available, else fallback."""
    ablation_path = Path(__file__).resolve().parents[1] / "docs" / "phase4_ablation.json"
    if not ablation_path.exists():
        print(f"phase4_ablation.json not found — using default {DEFAULT_WINNER_METHOD} {DEFAULT_WINNER_FREQ}")
        return DEFAULT_WINNER_METHOD, DEFAULT_WINNER_FREQ
    data = json.loads(ablation_path.read_text())
    winner_key = data["winner"]
    if winner_key.endswith("_monthly"):
        return winner_key.removesuffix("_monthly"), "ME"
    if winner_key.endswith("_weekly"):
        return winner_key.removesuffix("_weekly"), "W-FRI"
    # Constraint-set winner from Axis 2 — falls back to MV rank monthly
    return "M5_mv_rank", "ME"


def _sizing_fn(method: str):
    return {
        "M0_ew": lambda s, v: equal_weight_top_frac(s, TOP_FRAC),
        "M1_rank": lambda s, v: rank_weighted_top_frac(s, TOP_FRAC),
        "M2_invvol": lambda s, v: inverse_vol_top_frac(s, v, TOP_FRAC),
        "M3_predweight": lambda s, v: prediction_weighted_top_frac(s, TOP_FRAC),
        "M4_pred_invvol": lambda s, v: pred_x_invvol_top_frac(s, v, TOP_FRAC),
    }.get(method)


def _long_short_weights(
    scores: pd.DataFrame, vols: pd.DataFrame, sizer, gross_long: float = 1.0, gross_short: float = 1.0
) -> pd.DataFrame:
    """Long top-decile + short bottom-decile, dollar-neutral (gross = 2)."""
    long_w = sizer(scores, vols) * gross_long
    # Short bottom decile by flipping sign of scores → top becomes bottom
    short_scores = -scores
    short_w = sizer(short_scores, vols) * gross_short * -1   # negative weights
    combined = long_w.add(short_w, fill_value=0.0)
    return combined


def _apply_borrow_fee(net_returns: pd.Series, weights: pd.DataFrame,
                     borrow_bps_annual: float) -> pd.Series:
    """Subtract daily borrow fee on the short book from net returns."""
    short_gross = weights.clip(upper=0).abs().sum(axis=1)   # daily short-side gross
    daily_borrow_drag = short_gross * (borrow_bps_annual / 10_000 / 252)
    daily_borrow_drag = daily_borrow_drag.reindex(net_returns.index).fillna(0.0)
    return net_returns - daily_borrow_drag


def run(verbose: bool = True) -> dict[str, Any]:
    def say(m: str = "") -> None:
        if verbose:
            print(m)

    method, freq_alias = _load_winner()
    freq_label = "monthly" if freq_alias == "ME" else "weekly"
    sizer = _sizing_fn(method)
    if sizer is None:
        say(f"Method {method} does not support long-short in this script (needs simple sizing)")
        say(f"Falling back to M2_invvol (best simple sizer per Axis 1)")
        method = "M2_invvol"
        sizer = _sizing_fn(method)

    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    market_prices = get_ohlcv(["SPY"], start, end).pivot(
        index="date", columns="ticker", values="close"
    )["SPY"]

    preds = pd.read_parquet(PREDS_CACHE)["prediction"]
    preds_wide = preds.unstack("ticker")
    vol_daily = realized_vol(prices, lookback=60)

    scores = preds_wide.groupby(pd.Grouper(freq=freq_alias)).last()
    vols = vol_daily.groupby(pd.Grouper(freq=freq_alias)).last()

    split = make_split(prices.index)
    dev_dates = prices.index[np.concatenate([split.train, split.val])]

    say("=" * 78)
    say(f"Phase 4.F — Long-short exploration")
    say(f"  Base sizing: {method}, {freq_label}")
    say(f"  Gross exposure: 200% (dollar-neutral)")
    say(f"  Borrow fee: {BORROW_FEE_BPS_ANNUAL} bps annualised on short book")
    say("=" * 78)

    # ---- Long-only baseline (winner) ----
    long_only_w = sizer(scores, vols)
    bt_long = run_portfolio_backtest(long_only_w, prices, cost_config=CostConfig(), dev_dates=dev_dates)
    sr_long = float(sharpe(bt_long.net_returns))
    ci_long = block_bootstrap_sharpe(bt_long.net_returns, n_iters=BOOTSTRAP_N, block_len=5)
    say(f"\nLong-only baseline ({method}_{freq_label}):")
    say(f"  Sharpe = {sr_long:+.2f} [{ci_long.ci_low:+.2f}, {ci_long.ci_high:+.2f}]")
    say(f"  MDD = {max_drawdown(bt_long.net_returns):.1%}")

    # ---- Long-short ----
    ls_w = _long_short_weights(scores, vols, sizer, gross_long=1.0, gross_short=1.0)
    bt_ls = run_portfolio_backtest(ls_w, prices, cost_config=CostConfig(), dev_dates=dev_dates)
    ls_net_with_borrow = _apply_borrow_fee(bt_ls.net_returns, bt_ls.weights, BORROW_FEE_BPS_ANNUAL)
    sr_ls = float(sharpe(ls_net_with_borrow))
    ci_ls = block_bootstrap_sharpe(ls_net_with_borrow, n_iters=BOOTSTRAP_N, block_len=5)
    say(f"\nLong-short 100/100 (gross 200%):")
    say(f"  Sharpe = {sr_ls:+.2f} [{ci_ls.ci_low:+.2f}, {ci_ls.ci_high:+.2f}]")
    say(f"  MDD = {max_drawdown(ls_net_with_borrow):.1%}")

    # ---- Delta LS vs Long-only ----
    d = block_bootstrap_delta_sharpe(
        ls_net_with_borrow, bt_long.net_returns, n_iters=BOOTSTRAP_N, block_len=5,
    )
    say(f"\nΔSharpe (long-short − long-only) = {d.mean:+.2f} [{d.ci_low:+.2f}, {d.ci_high:+.2f}]")

    excludes_zero = d.ci_low > 0 or d.ci_high < 0
    say(f"CI {'EXCLUDES' if excludes_zero else 'INCLUDES'} zero → "
        f"{'long-short adds value' if d.mean > 0 and excludes_zero else 'long-short is not statistically distinguishable' if not excludes_zero else 'long-short is WORSE'}")

    # Log trial
    log_trial(TrialRecord(
        trial_id=f"phase4F_long_short_{method}_{freq_label}",
        phase="phase_4_long_short",
        target_definition="forward_h20_excess_pit_a3signal",
        horizon=20,
        model="A3_LightGBM_frozen",
        model_params={"method": method, "freq": freq_alias, "gross_long": 1.0, "gross_short": 1.0,
                       "borrow_bps_annual": BORROW_FEE_BPS_ANNUAL},
        portfolio_rule=f"long_short_100_100_{method}_{freq_label}",
        primary_metric={
            "sharpe": sr_ls,
            "sharpe_ci": [ci_ls.ci_low, ci_ls.ci_high],
            "delta_vs_long_only": {"mean": d.mean, "ci_low": d.ci_low, "ci_high": d.ci_high},
        },
        secondary_metrics={
            "mdd": float(max_drawdown(ls_net_with_borrow)),
            "long_only_sharpe": sr_long,
        },
    ))

    payload = {
        "method": method,
        "freq": freq_label,
        "long_only_sharpe": sr_long,
        "long_only_sharpe_ci": [ci_long.ci_low, ci_long.ci_high],
        "long_short_sharpe": sr_ls,
        "long_short_sharpe_ci": [ci_ls.ci_low, ci_ls.ci_high],
        "delta_ls_vs_long_only": {"mean": d.mean, "ci_low": d.ci_low, "ci_high": d.ci_high},
        "borrow_fee_bps_annual": BORROW_FEE_BPS_ANNUAL,
    }
    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase4_long_short.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    say(f"\nResults saved to {out_path.name}")
    return payload


if __name__ == "__main__":
    run()
