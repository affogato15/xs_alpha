"""Ridge regression wrapper with per-fit feature standardisation.

The ridge model is Phase 2's *linear floor*: if standardised ridge shows
no rank IC on the feature set, it means either (a) the features carry no
signal or (b) the pipeline is wired wrong. In either case, LightGBM
(Phase 2.E) will not rescue the result.

Standardisation is per-fit (mean/std learned from train, applied to val/
test) to avoid leaking scale statistics across the train/val boundary.
Zero-variance columns get their std replaced with 1 to skip the divide-
by-zero without silently dropping the feature.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge


class RidgeModel:
    """sklearn Ridge with named-feature standardisation and coefficient access."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.feature_names_: list[str] | None = None
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None
        self.model_: Ridge | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeModel":
        self.feature_names_ = list(X.columns)
        self.mean_ = X.mean()
        std = X.std(ddof=1)
        # Zero-variance columns → std=1 so standardisation is a no-op
        # (the column will simply contribute zero after mean-subtraction).
        self.std_ = std.where(std > 0, 1.0)
        X_std = (X - self.mean_) / self.std_
        self.model_ = Ridge(alpha=self.alpha).fit(X_std.to_numpy(), y.to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model_ is None or self.feature_names_ is None:
            raise RuntimeError("RidgeModel.fit was not called")
        X_std = (X[self.feature_names_] - self.mean_) / self.std_
        preds = self.model_.predict(X_std.to_numpy())
        return pd.Series(preds, index=X.index, name="prediction")

    @property
    def coef_(self) -> pd.Series:
        """Standardised coefficients keyed by feature name."""
        if self.model_ is None or self.feature_names_ is None:
            raise RuntimeError("RidgeModel.fit was not called")
        return pd.Series(self.model_.coef_, index=self.feature_names_, name="coef")


def train_ridge(X: pd.DataFrame, y: pd.Series, alpha: float = 1.0) -> RidgeModel:
    return RidgeModel(alpha=alpha).fit(X, y)
