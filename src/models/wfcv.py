"""Generic walk-forward cross-validation evaluator.

Given a feature matrix and target series (both indexed by `(date, ticker)`),
run `walk_forward_purged` folds with model-training and IC evaluation per
fold. Returns per-fold ICs plus aggregate statistics and optionally a
coefficient/importance history for tracing what the model learned.

Any model with a `.fit(X, y).predict(X)` interface works. If it also
exposes a `.coef_` or `.feature_importances_` attribute keyed by feature
name, per-fold values are averaged and returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.metrics.cross_section import rank_ic
from src.validation.splits import walk_forward_purged


@dataclass(frozen=True)
class WalkForwardResult:
    per_fold_ic_mean: list[float]
    per_fold_ic_tstat: list[float]
    per_fold_n_dates: list[int]
    aggregate_ic_mean: float
    aggregate_ic_tstat: float
    mean_importance: pd.Series
    val_predictions: pd.Series   # concatenated OOS predictions across folds


def walk_forward_train_eval(
    features: pd.DataFrame,
    target: pd.Series,
    dates: pd.DatetimeIndex,
    train_fn: Callable[[pd.DataFrame, pd.Series], object],
    *,
    n_folds: int,
    forward_horizon: int,
    embargo: int,
    label: str,
    importance_attr: str = "coef_",
) -> WalkForwardResult:
    """Walk-forward evaluate `train_fn` on `(features, target)` over `dates`.

    Feature and target indexes must be a two-level `(date, ticker)`
    MultiIndex. `dates` is the outer-level dev window used for fold
    positioning (usually the union of `train` and `val` block dates).
    """
    folds = walk_forward_purged(
        dates,
        n_folds=n_folds,
        forward_horizon=forward_horizon,
        embargo=embargo,
        label=label,
    )

    per_fold_ic_mean: list[float] = []
    per_fold_ic_tstat: list[float] = []
    per_fold_n_dates: list[int] = []
    importance_history: list[pd.Series] = []
    val_pred_parts: list[pd.Series] = []

    for f in folds:
        train_dates = dates[f.train_idx]
        val_dates = dates[f.val_idx]

        train_df = _align(features, target, train_dates)
        val_df = _align(features, target, val_dates)
        if train_df.empty or val_df.empty:
            per_fold_ic_mean.append(float("nan"))
            per_fold_ic_tstat.append(float("nan"))
            per_fold_n_dates.append(0)
            continue

        X_train = train_df.drop(columns=["__target__"])
        y_train = train_df["__target__"]
        X_val = val_df.drop(columns=["__target__"])
        y_val = val_df["__target__"]

        model = train_fn(X_train, y_train)
        preds = model.predict(X_val)
        preds.name = "prediction"

        ic = rank_ic(preds, y_val)
        per_fold_ic_mean.append(ic.mean)
        per_fold_ic_tstat.append(ic.t_stat)
        per_fold_n_dates.append(ic.n_dates)
        val_pred_parts.append(preds)

        if hasattr(model, importance_attr):
            imp = getattr(model, importance_attr)
            if isinstance(imp, pd.Series):
                importance_history.append(imp)

    ic_arr = np.asarray([m for m in per_fold_ic_mean if not np.isnan(m)])
    aggregate_mean = float(ic_arr.mean()) if len(ic_arr) else float("nan")
    if len(ic_arr) > 1 and ic_arr.std(ddof=1) > 0:
        aggregate_tstat = float(aggregate_mean / (ic_arr.std(ddof=1) / np.sqrt(len(ic_arr))))
    else:
        aggregate_tstat = float("nan")

    if importance_history:
        mean_importance = pd.concat(importance_history, axis=1).mean(axis=1).rename("mean_importance")
    else:
        mean_importance = pd.Series(dtype=float)

    val_predictions = (
        pd.concat(val_pred_parts).sort_index()
        if val_pred_parts
        else pd.Series(dtype=float, name="prediction")
    )

    return WalkForwardResult(
        per_fold_ic_mean=per_fold_ic_mean,
        per_fold_ic_tstat=per_fold_ic_tstat,
        per_fold_n_dates=per_fold_n_dates,
        aggregate_ic_mean=aggregate_mean,
        aggregate_ic_tstat=aggregate_tstat,
        mean_importance=mean_importance,
        val_predictions=val_predictions,
    )


def _align(features: pd.DataFrame, target: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Restrict features + target to `dates`, drop rows with any NaN."""
    date_lvl = features.index.get_level_values("date")
    mask = date_lvl.isin(dates)
    fsub = features.loc[mask]
    tsub = target.loc[target.index.get_level_values("date").isin(dates)]
    df = fsub.join(tsub.rename("__target__"), how="inner")
    return df.dropna()
