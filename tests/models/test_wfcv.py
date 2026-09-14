import numpy as np
import pandas as pd
import pytest

from src.models.ridge import train_ridge
from src.models.wfcv import walk_forward_train_eval
from src.validation import splits as splits_mod


@pytest.fixture
def audit_path(tmp_path, monkeypatch):
    p = tmp_path / "split_audit.jsonl"
    monkeypatch.setattr(splits_mod, "AUDIT_LOG_PATH", p)
    return p


def _synth_dataset(n_dates: int = 200, n_tickers: int = 30, seed: int = 0):
    """Build a synthetic (features, target) dataset with a real linear signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_dates, name="date")
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    # 3 features. True target = 2*f0 - f1 + noise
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
    return features, y, dates


def test_wfcv_runs_and_produces_positive_ic_on_planted_signal(audit_path):
    features, target, dates = _synth_dataset()
    result = walk_forward_train_eval(
        features,
        target,
        dates,
        train_fn=lambda X, y: train_ridge(X, y, alpha=0.1),
        n_folds=3,
        forward_horizon=1,
        embargo=1,
        label="test_wfcv",
    )
    # With a strong planted signal, IC should be positive and t-stat > 0
    assert result.aggregate_ic_mean > 0.3
    assert len(result.per_fold_ic_mean) == 3
    assert not result.mean_importance.empty


def test_wfcv_writes_audit_entry(audit_path):
    features, target, dates = _synth_dataset()
    walk_forward_train_eval(
        features,
        target,
        dates,
        train_fn=lambda X, y: train_ridge(X, y),
        n_folds=3,
        forward_horizon=1,
        embargo=1,
        label="unit_test_wfcv_audit",
    )
    assert audit_path.exists()
    import json
    events = [json.loads(l) for l in audit_path.read_text().splitlines()]
    assert any(e.get("label") == "unit_test_wfcv_audit" for e in events)


def test_wfcv_returns_concatenated_val_predictions(audit_path):
    features, target, dates = _synth_dataset()
    result = walk_forward_train_eval(
        features,
        target,
        dates,
        train_fn=lambda X, y: train_ridge(X, y),
        n_folds=3,
        forward_horizon=1,
        embargo=1,
        label="test_val_preds",
    )
    # Concatenated predictions cover the val folds' dates
    assert not result.val_predictions.empty
    unique_dates = result.val_predictions.index.get_level_values("date").unique()
    assert len(unique_dates) > 0


def test_wfcv_handles_shuffled_target_as_baseline(audit_path):
    """Shuffled target should yield near-zero aggregate IC."""
    from src.leakage import shuffle_target
    features, target, dates = _synth_dataset()
    shuffled = shuffle_target(target, seed=0)
    result = walk_forward_train_eval(
        features,
        shuffled,
        dates,
        train_fn=lambda X, y: train_ridge(X, y),
        n_folds=3,
        forward_horizon=1,
        embargo=1,
        label="test_shuffled_baseline",
    )
    assert abs(result.aggregate_ic_mean) < 0.1
