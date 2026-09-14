"""Train LightGBM regressor via purged/embargoed walk-forward CV on the
real Phase 2 universe. Mirrors scripts/train_ridge_wfcv.py so per-fold
IC, aggregate IC, feature importances, and the noise-tripwire report
line up column-for-column.

Usage: ``uv run python scripts/train_lgbm_wfcv.py``
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np

from src.benchmarks.suite import long_to_wide_close
from src.data.ohlcv import get_ohlcv
from src.features.build import load_or_build_feature_matrix
from src.features.targets import (
    TARGET_HORIZON,
    load_or_build_targets,
    pit_membership_matrix,
)
from src.leakage.checks import (
    NOISE_COLUMN,
    add_noise_feature,
    assert_noise_not_important,
)
from src.models.lightgbm_regression import DEFAULT_NUM_BOOST_ROUND, train_lgbm
from src.models.wfcv import walk_forward_train_eval
from src.universe.pit import universe_union
from src.validation.splits import make_split

N_FOLDS = 5
NOISE_SEED = 42


def run() -> dict:
    start, end = date(2015, 1, 1), date.today()
    tickers = universe_union(start, end)
    long_df = get_ohlcv(tickers, start, end)
    prices = long_to_wide_close(long_df)
    volume = long_df.pivot(index="date", columns="ticker", values="volume").sort_index()

    print("Loading feature matrix and targets ...")
    features = load_or_build_feature_matrix(prices, volume)
    pit = pit_membership_matrix(prices.index, list(prices.columns))
    targets_df = load_or_build_targets(prices, pit_membership=pit)
    target = targets_df[f"target_h{TARGET_HORIZON}"]

    features = add_noise_feature(features, seed=NOISE_SEED)

    split = make_split(prices.index)
    dev_positions = np.concatenate([split.train, split.val])
    dev_dates = prices.index[dev_positions]

    print(
        f"\nLightGBM walk-forward: {len(features.columns)} features, "
        f"TARGET_HORIZON={TARGET_HORIZON}, {N_FOLDS} folds, "
        f"num_boost_round={DEFAULT_NUM_BOOST_ROUND}"
    )

    result = walk_forward_train_eval(
        features,
        target,
        dev_dates,
        train_fn=lambda X, y: train_lgbm(X, y),
        n_folds=N_FOLDS,
        forward_horizon=TARGET_HORIZON,
        embargo=TARGET_HORIZON,
        label="phase2_lgbm_wfcv",
        importance_attr="feature_importances_",
    )

    print("\nPer-fold IC:")
    for i, (m, t, n) in enumerate(
        zip(result.per_fold_ic_mean, result.per_fold_ic_tstat, result.per_fold_n_dates)
    ):
        print(f"  fold {i}: n_dates={n:>4d}, IC={m:+.4f}, t={t:+.2f}")
    print(
        f"\nAggregate IC across folds: mean={result.aggregate_ic_mean:+.4f}, "
        f"t={result.aggregate_ic_tstat:+.2f}"
    )

    imp = result.mean_importance.sort_values(ascending=False)
    print(f"\nTop-10 features by mean gain-based importance:")
    for i, (name, val) in enumerate(imp.head(10).items()):
        marker = "  <-- noise" if name == NOISE_COLUMN else ""
        print(f"  {i+1:>2d}. {name:<28s} {val:>10.1f}{marker}")

    noise_rank = int(imp.index.get_loc(NOISE_COLUMN)) + 1
    print(f"\nnoise column ranked #{noise_rank} of {len(imp)}")
    assert_noise_not_important(imp, top_k=5)
    print(f"✓ assert_noise_not_important (top_k=5): passed")

    return {
        "aggregate_ic_mean": result.aggregate_ic_mean,
        "aggregate_ic_tstat": result.aggregate_ic_tstat,
        "per_fold_ic_mean": result.per_fold_ic_mean,
        "per_fold_ic_tstat": result.per_fold_ic_tstat,
        "n_features": len(features.columns),
        "noise_rank": noise_rank,
        "top_features": imp.head(10).to_dict(),
    }


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
