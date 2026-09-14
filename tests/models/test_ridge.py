import numpy as np
import pandas as pd
import pytest

from src.models.ridge import RidgeModel, train_ridge


def _linear_data(n_samples: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_features = 5
    X = pd.DataFrame(
        rng.standard_normal((n_samples, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    true_coef = np.array([1.0, -0.5, 0.3, 0.0, 0.0])
    y = pd.Series(X.to_numpy() @ true_coef + rng.standard_normal(n_samples) * 0.1)
    return X, y, true_coef


def test_ridge_recovers_direction_of_true_coefficients():
    X, y, true_coef = _linear_data()
    model = train_ridge(X, y, alpha=0.1)
    assert model.coef_.loc["f0"] > 0
    assert model.coef_.loc["f1"] < 0
    assert model.coef_.loc["f2"] > 0
    # f3, f4 have true coef 0; ridge shrinks these toward 0
    assert abs(model.coef_.loc["f3"]) < 0.15
    assert abs(model.coef_.loc["f4"]) < 0.15


def test_predictions_align_with_index():
    X, y, _ = _linear_data(100)
    X.index = pd.date_range("2024-01-01", periods=100)
    model = train_ridge(X, y)
    preds = model.predict(X)
    assert (preds.index == X.index).all()


def test_zero_variance_column_does_not_break():
    """A column with zero variance is left alone (std=1 fallback)."""
    X = pd.DataFrame({"a": np.arange(10, dtype=float), "constant": [5.0] * 10})
    y = pd.Series(np.arange(10, dtype=float))
    model = train_ridge(X, y)
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert model.coef_.loc["constant"] == pytest.approx(0.0, abs=1e-10)


def test_predict_before_fit_raises():
    model = RidgeModel()
    with pytest.raises(RuntimeError):
        model.predict(pd.DataFrame({"a": [1.0]}))


def test_predict_uses_stored_feature_order():
    """Reordered columns at predict time should still work."""
    X, y, _ = _linear_data(100)
    model = train_ridge(X, y)
    X_reordered = X[list(reversed(X.columns))]
    # Predictions on reordered X match predictions on original X
    p_orig = model.predict(X)
    p_reord = model.predict(X_reordered)
    pd.testing.assert_series_equal(p_orig, p_reord)


def test_coef_before_fit_raises():
    model = RidgeModel()
    with pytest.raises(RuntimeError):
        _ = model.coef_
