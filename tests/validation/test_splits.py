import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.validation import splits as splits_mod
from src.validation.splits import (
    Fold,
    Split,
    make_split,
    read_locked_test,
    walk_forward_purged,
)


@pytest.fixture
def audit_path(tmp_path, monkeypatch):
    p = tmp_path / "split_audit.jsonl"
    monkeypatch.setattr(splits_mod, "AUDIT_LOG_PATH", p)
    return p


def _daily(n: int, start: str = "2020-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n, name="date")


# ---- make_split ----------------------------------------------------------


def test_make_split_blocks_are_disjoint_and_ordered():
    dates = _daily(1000)
    s = make_split(dates)
    all_idx = np.concatenate([s.train, s.val, s.wfoos, s.locked_test])
    assert len(np.unique(all_idx)) == len(all_idx), "blocks overlap"
    assert (np.diff(all_idx) >= 0).all(), "blocks not chronological"
    assert set(all_idx) == set(range(1000))


def test_make_split_respects_fractions_approximately():
    dates = _daily(1000)
    s = make_split(dates, train_frac=0.5, val_frac=0.25, wfoos_frac=0.15, locked_test_frac=0.10)
    assert abs(len(s.train) - 500) <= 1
    assert abs(len(s.val) - 250) <= 1
    assert abs(len(s.wfoos) - 150) <= 1
    assert abs(len(s.locked_test) - 100) <= 1


def test_make_split_rejects_bad_fractions():
    dates = _daily(100)
    with pytest.raises(ValueError, match="sum"):
        make_split(dates, 0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="non-negative"):
        make_split(dates, -0.1, 0.4, 0.4, 0.3)


def test_make_split_rejects_non_datetime_index():
    with pytest.raises(TypeError):
        make_split(pd.Index(range(100)))


# ---- walk_forward_purged: geometry --------------------------------------


def test_walk_forward_no_train_val_overlap(audit_path):
    dates = _daily(500)
    folds = walk_forward_purged(dates, n_folds=5, forward_horizon=20, embargo=20, label="t")
    for f in folds:
        assert not set(f.train_idx.tolist()) & set(f.val_idx.tolist())


def test_walk_forward_val_blocks_are_disjoint(audit_path):
    dates = _daily(500)
    folds = walk_forward_purged(dates, n_folds=5, forward_horizon=10, embargo=10, label="t")
    seen: set[int] = set()
    for f in folds:
        idx = set(f.val_idx.tolist())
        assert not (seen & idx)
        seen |= idx


# ---- Purge --------------------------------------------------------------


def test_purge_drops_pre_val_positions_whose_target_overlaps_val(audit_path):
    dates = _daily(500)
    h = 20
    folds = walk_forward_purged(dates, n_folds=4, forward_horizon=h, embargo=0, label="t")
    for f in folds:
        val_start = int(f.val_idx.min())
        pre_train = f.train_idx[f.train_idx < val_start]
        # target window [t, t+h] must not touch val_start
        assert (pre_train + h < val_start).all(), (
            f"fold {f.fold_id}: pre-val training rows overlap val on their target horizon"
        )


def test_purge_zero_horizon_is_no_op(audit_path):
    dates = _daily(500)
    folds = walk_forward_purged(dates, n_folds=4, forward_horizon=0, embargo=0, label="t")
    n = len(dates)
    for f in folds:
        expected = np.setdiff1d(np.arange(n), f.val_idx)
        np.testing.assert_array_equal(np.sort(f.train_idx), expected)


# ---- Embargo ------------------------------------------------------------


def test_embargo_removes_k_positions_after_val(audit_path):
    dates = _daily(500)
    k = 15
    folds = walk_forward_purged(dates, n_folds=4, forward_horizon=0, embargo=k, label="t")
    for f in folds:
        val_end = int(f.val_idx.max()) + 1
        immediately_after = np.arange(val_end, min(val_end + k, len(dates)))
        assert not set(immediately_after.tolist()) & set(f.train_idx.tolist()), (
            f"fold {f.fold_id}: embargo failed to remove first {k} post-val positions"
        )
        # And position val_end + k IS in training
        if val_end + k < len(dates):
            assert (val_end + k) in f.train_idx.tolist()


def test_embargo_zero_is_no_op(audit_path):
    dates = _daily(500)
    folds = walk_forward_purged(dates, n_folds=4, forward_horizon=0, embargo=0, label="t")
    n = len(dates)
    for f in folds:
        expected = np.setdiff1d(np.arange(n), f.val_idx)
        np.testing.assert_array_equal(np.sort(f.train_idx), expected)


# ---- Validation errors --------------------------------------------------


def test_walk_forward_rejects_non_monotonic(audit_path):
    dates = pd.DatetimeIndex(["2020-01-05", "2020-01-01", "2020-01-10"])
    with pytest.raises(ValueError, match="sorted"):
        walk_forward_purged(dates, n_folds=2, forward_horizon=1, embargo=1, label="t")


def test_walk_forward_rejects_duplicates(audit_path):
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"])
    with pytest.raises(ValueError, match="duplicates"):
        walk_forward_purged(dates, n_folds=2, forward_horizon=1, embargo=1, label="t")


def test_walk_forward_requires_label(audit_path):
    dates = _daily(100)
    with pytest.raises(ValueError, match="label"):
        walk_forward_purged(dates, n_folds=3, forward_horizon=5, embargo=5, label="")


def test_walk_forward_rejects_too_many_folds(audit_path):
    dates = _daily(10)
    with pytest.raises(ValueError, match="too large"):
        walk_forward_purged(dates, n_folds=20, forward_horizon=1, embargo=1, label="t")


# ---- Audit log ----------------------------------------------------------


def test_walk_forward_writes_audit_entry(audit_path):
    dates = _daily(500)
    walk_forward_purged(dates, n_folds=3, forward_horizon=10, embargo=10, label="target_horizon_sweep")

    assert audit_path.exists()
    lines = audit_path.read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "walk_forward"
    assert entry["label"] == "target_horizon_sweep"
    assert entry["n_folds"] == 3
    assert entry["forward_horizon"] == 10
    assert entry["embargo"] == 10
    assert entry["n_dates"] == 500


def test_audit_disabled_flag_skips_log(audit_path):
    dates = _daily(500)
    walk_forward_purged(dates, n_folds=3, forward_horizon=10, embargo=10, label="dry", audit=False)
    assert not audit_path.exists()


# ---- Locked test tripwire -----------------------------------------------


def test_read_locked_test_returns_the_block_and_audits(audit_path):
    dates = _daily(1000)
    s = make_split(dates)
    idx = read_locked_test(s, justification="final DSR-deflated readout")

    np.testing.assert_array_equal(idx, s.locked_test)
    entry = json.loads(audit_path.read_text().splitlines()[-1])
    assert entry["event"] == "locked_test_read"
    assert entry["justification"] == "final DSR-deflated readout"
    assert entry["n_positions"] == len(s.locked_test)
    assert "caller_stack" in entry


def test_read_locked_test_requires_justification(audit_path):
    dates = _daily(1000)
    s = make_split(dates)
    with pytest.raises(ValueError, match="justification"):
        read_locked_test(s, justification="")


def test_read_locked_test_warn_logged(audit_path, caplog):
    import logging as _logging
    caplog.set_level(_logging.WARNING, logger="src.validation.splits")

    dates = _daily(1000)
    s = make_split(dates)
    read_locked_test(s, justification="one-shot end-of-project readout")

    warns = [r for r in caplog.records if r.levelno == _logging.WARNING]
    assert any("LOCKED_TEST" in r.getMessage() for r in warns)
