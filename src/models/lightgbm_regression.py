"""LightGBM gradient-boosted regressor for cross-sectional excess return.

The workhorse model in Phase 2. Unlike ridge, LightGBM can capture (a)
non-linearities in individual features and (b) interactions between them
— either of which might explain why per-fold ridge IC flipped sign
between regimes.

Defaults are deliberately conservative for a baseline: slow learning
rate, strong `min_data_in_leaf` regularisation, feature and bagging
sub-sampling, and a modest number of boosting rounds. No early stopping
in the walk-forward loop (that would require a further train/val split
within each fold, deferred to Phase 3+ when we start doing hyper-
parameter selection).
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "l2",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "num_threads": 0,
}
DEFAULT_NUM_BOOST_ROUND = 300


class LGBMModel:
    """LightGBM regressor with named-feature training and importance access."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
    ) -> None:
        self.params = dict(DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.num_boost_round = num_boost_round
        self.feature_names_: list[str] | None = None
        self.model_: lgb.Booster | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LGBMModel":
        self.feature_names_ = list(X.columns)
        train_data = lgb.Dataset(
            X.to_numpy(),
            label=y.to_numpy(),
            feature_name=self.feature_names_,
            free_raw_data=False,
        )
        self.model_ = lgb.train(
            self.params,
            train_data,
            num_boost_round=self.num_boost_round,
            callbacks=[lgb.log_evaluation(0)],
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model_ is None or self.feature_names_ is None:
            raise RuntimeError("LGBMModel.fit was not called")
        preds = self.model_.predict(X[self.feature_names_].to_numpy())
        return pd.Series(preds, index=X.index, name="prediction")

    @property
    def feature_importances_(self) -> pd.Series:
        """Gain-based importance per feature. Non-negative; sums to total gain."""
        if self.model_ is None or self.feature_names_ is None:
            raise RuntimeError("LGBMModel.fit was not called")
        return pd.Series(
            self.model_.feature_importance(importance_type="gain"),
            index=self.feature_names_,
            name="feature_importance",
        )


def train_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict[str, Any] | None = None,
    num_boost_round: int = DEFAULT_NUM_BOOST_ROUND,
) -> LGBMModel:
    return LGBMModel(params=params, num_boost_round=num_boost_round).fit(X, y)
