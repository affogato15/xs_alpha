"""Research-trial registry.

Every model / hyperparameter / feature-set combination we evaluate against
real data is a "trial" in the multiple-testing sense. Deflated Sharpe Ratio
(López de Prado 2014) requires knowing how many trials were tried to
produce the winner — otherwise `n_trials = 1` is dishonestly optimistic.

This module makes trials auditable. Every Phase 3+ script that trains a
model on real data should append a `TrialRecord` here; later analyses
count the log to plug a realistic `n_trials` into DSR.

The log is intentionally append-only JSONL at `logs/trials.jsonl` (same
directory as split_audit). Gitignored by the `/logs/` rule.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.settings import BASE_DIR

TRIALS_LOG_PATH = BASE_DIR / "logs" / "trials.jsonl"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TrialRecord:
    """One row in the research trial log.

    Fields are deliberately loosely typed (Any/dict) so callers can record
    whatever context makes their trial reproducible without breaking the
    schema when a new field type appears.
    """
    trial_id: str
    phase: str
    target_definition: str = ""
    horizon: int = 0
    feature_set_hash: str = ""
    model: str = ""
    model_params: dict[str, Any] = field(default_factory=dict)
    portfolio_rule: str = ""
    primary_metric: dict[str, Any] = field(default_factory=dict)
    secondary_metrics: dict[str, Any] = field(default_factory=dict)
    reason_for_next_trial: str = ""
    timestamp: str = field(default_factory=_now_iso)


def log_trial(record: TrialRecord, path: Path | None = None) -> None:
    """Append a single JSON line for the record."""
    p = path or TRIALS_LOG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(asdict(record), default=str) + "\n")


def load_trials(
    filter_fn: Callable[[dict], bool] | None = None,
    path: Path | None = None,
) -> list[dict]:
    """Return the trials in the log, optionally filtered."""
    p = path or TRIALS_LOG_PATH
    if not p.exists():
        return []
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if filter_fn is None or filter_fn(obj):
                out.append(obj)
    return out


def count_trials(
    filter_fn: Callable[[dict], bool] | None = None,
    path: Path | None = None,
) -> int:
    return len(load_trials(filter_fn=filter_fn, path=path))
