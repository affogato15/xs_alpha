"""Placebo strategy test.

Strategy-level analogue of the Phase 0.H `shuffle_target` check. The
target-shuffle destroys `(features → target)` alignment at the target end;
placebo shuffles the FEATURE side (row-wise permutation of X values while
keeping the index aligned to y). Either destroys the learnable signal and
produces a "null" model.

Retraining N times on shuffled data and evaluating on a held-out set gives
an empirical distribution of the metric under the null of no signal. The
real strategy's percentile against this distribution answers "is this
result statistically better than a random model would give?".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.metrics.cross_section import rank_ic


@dataclass(frozen=True)
class PlaceboResult:
    real: float
    distribution: np.ndarray
    percentile: float          # fraction of placebo runs below `real`, in [0, 1]
    p_value: float             # 1 - percentile (probability of seeing this by chance)


def placebo_strategy_test(
    train_fn: Callable[[pd.DataFrame, pd.Series], object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_iters: int = 200,
    metric_fn: Callable[[pd.Series, pd.Series], float] | None = None,
    seed: int = 0,
) -> PlaceboResult:
    """Compare the real (unshuffled) metric to the distribution obtained by
    row-shuffling X_train and retraining.

    Parameters
    ----------
    train_fn : callable
        `(X, y) -> model`. The model must expose `.predict(X) -> pd.Series`.
    X_train, y_train : aligned by index.
    X_val, y_val : aligned by index.
    n_iters : number of placebo retrainings.
    metric_fn : `(preds, targets) -> float`. Defaults to mean rank IC.
    """
    if metric_fn is None:
        metric_fn = lambda p, t: rank_ic(p, t).mean

    real_model = train_fn(X_train, y_train)
    real_preds = real_model.predict(X_val)
    real_metric = float(metric_fn(real_preds, y_val))

    rng = np.random.default_rng(seed)
    distribution = np.empty(n_iters, dtype=float)
    train_arr = X_train.to_numpy()
    for i in range(n_iters):
        perm = rng.permutation(len(X_train))
        X_shuffled = pd.DataFrame(
            train_arr[perm], index=X_train.index, columns=X_train.columns
        )
        m = train_fn(X_shuffled, y_train)
        p = m.predict(X_val)
        distribution[i] = float(metric_fn(p, y_val))

    below = float(np.mean(distribution < real_metric))
    return PlaceboResult(
        real=real_metric,
        distribution=distribution,
        percentile=below,
        p_value=1.0 - below,
    )
