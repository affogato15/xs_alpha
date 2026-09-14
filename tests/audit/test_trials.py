from pathlib import Path

import pytest

from src.audit.trials import (
    TrialRecord,
    count_trials,
    load_trials,
    log_trial,
)


def test_log_appends_and_count_reads(tmp_path):
    log = tmp_path / "trials.jsonl"
    log_trial(TrialRecord(trial_id="t1", phase="phase_2"), path=log)
    log_trial(TrialRecord(trial_id="t2", phase="phase_3", horizon=20), path=log)

    assert count_trials(path=log) == 2

    all_trials = load_trials(path=log)
    assert [t["trial_id"] for t in all_trials] == ["t1", "t2"]
    assert all_trials[1]["horizon"] == 20


def test_filter_fn(tmp_path):
    log = tmp_path / "trials.jsonl"
    log_trial(TrialRecord(trial_id="t1", phase="phase_2"), path=log)
    log_trial(TrialRecord(trial_id="t2", phase="phase_3"), path=log)
    log_trial(TrialRecord(trial_id="t3", phase="phase_3"), path=log)

    p3 = load_trials(lambda r: r["phase"] == "phase_3", path=log)
    assert [t["trial_id"] for t in p3] == ["t2", "t3"]
    assert count_trials(lambda r: r["phase"] == "phase_3", path=log) == 2


def test_missing_log_returns_empty(tmp_path):
    p = tmp_path / "does_not_exist.jsonl"
    assert count_trials(path=p) == 0
    assert load_trials(path=p) == []


def test_timestamp_auto_populated():
    record = TrialRecord(trial_id="abc", phase="phase_3")
    assert record.timestamp  # non-empty
    # ISO 8601 with timezone
    assert "T" in record.timestamp
    assert record.timestamp.endswith("+00:00") or "Z" in record.timestamp


def test_metric_dicts_preserve_arbitrary_shape(tmp_path):
    log = tmp_path / "trials.jsonl"
    log_trial(
        TrialRecord(
            trial_id="t1",
            phase="phase_3",
            primary_metric={"ic_mean": 0.011, "ci_low": -0.005, "ci_high": 0.026},
            secondary_metrics={"placebo_percentile": 0.90, "n_folds": 5},
            model_params={"num_leaves": 31, "learning_rate": 0.05},
        ),
        path=log,
    )
    out = load_trials(path=log)
    assert out[0]["primary_metric"]["ic_mean"] == 0.011
    assert out[0]["model_params"]["num_leaves"] == 31
