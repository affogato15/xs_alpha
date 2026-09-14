import numpy as np
import pandas as pd
import pytest

from src.models.lightgbm_regression import LGBMModel, train_lgbm


def _linear_data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    n_features = 5
    X = pd.DataFrame(
        rng.standard_normal((n, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    true_coef = np.array([1.0, -0.5, 0.3, 0.0, 0.0])
    y = pd.Series(X.to_numpy() @ true_coef + rng.standard_normal(n) * 0.1)
    return X, y


def test_lgbm_fits_and_predicts():
    X, y = _linear_data(1000)
    model = train_lgbm(X, y, num_boost_round=50)
    preds = model.predict(X)
    assert len(preds) == len(X)
    # In-sample predictions should track true target reasonably
    assert np.corrcoef(preds, y)[0, 1] > 0.5


def test_lgbm_predictions_align_with_index():
    X, y = _linear_data(200)
    X.index = pd.date_range("2024-01-01", periods=200)
    model = train_lgbm(X, y, num_boost_round=50)
    preds = model.predict(X)
    assert (preds.index == X.index).all()


def test_lgbm_feature_importances_nonneg_and_named():
    X, y = _linear_data(1000)
    model = train_lgbm(X, y, num_boost_round=100)
    imp = model.feature_importances_
    assert (imp >= 0).all()
    assert list(imp.index) == list(X.columns)
    # Features with non-zero true coefficient should have higher importance
    # than the two zero-coefficient features.
    signal_imp = imp.iloc[:3].sum()
    noise_imp = imp.iloc[3:].sum()
    assert signal_imp > noise_imp


def test_lgbm_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LGBMModel().predict(pd.DataFrame({"a": [1.0]}))


def test_lgbm_reordered_columns_at_predict():
    """Reordered columns at predict-time still work; the model uses stored names."""
    X, y = _linear_data(300)
    model = train_lgbm(X, y, num_boost_round=50)
    X_reordered = X[list(reversed(X.columns))]
    p_orig = model.predict(X)
    p_reord = model.predict(X_reordered)
    pd.testing.assert_series_equal(p_orig, p_reord)


def test_lgbm_integrates_with_wfcv():
    """LightGBM plays nicely with the walk-forward evaluator."""
    from src.models.wfcv import walk_forward_train_eval
    from src.validation import splits as splits_mod

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-02", periods=200, name="date")
    tickers = [f"T{i:02d}" for i in range(30)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    n = len(idx)
    features = pd.DataFrame(
        {
            "f0": rng.standard_normal(n),
            "f1": rng.standard_normal(n),
            "f2": rng.standard_normal(n),
        },
        index=idx,
    )
    y = 2 * features["f0"] - features["f1"] + rng.standard_normal(n) * 0.5

    # Redirect audit log to a temp file so the test doesn't touch project logs.
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        audit = f.name
    orig = splits_mod.AUDIT_LOG_PATH
    splits_mod.AUDIT_LOG_PATH = pd.Timestamp  # sentinel, won't be used
    try:
        splits_mod.AUDIT_LOG_PATH = type(orig)(audit)  # keep same type (Path)
        result = walk_forward_train_eval(
            features,
            y,
            dates,
            train_fn=lambda X, y: train_lgbm(X, y, num_boost_round=50),
            n_folds=3,
            forward_horizon=1,
            embargo=1,
            label="test_lgbm_wfcv",
            importance_attr="feature_importances_",
        )
    finally:
        splits_mod.AUDIT_LOG_PATH = orig

    assert result.aggregate_ic_mean > 0.2
    assert not result.mean_importance.empty
