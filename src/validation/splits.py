"""Splits and purged/embargoed walk-forward cross-validation.

Everything the honest research framework hangs on. Two primitives:

- `make_split(dates, ...)` — carves a sorted date index into four disjoint
  positional index arrays: `train / val / wfoos / locked_test`.
- `walk_forward_purged(dates, n_folds, forward_horizon, embargo, label=...)`
  — expanding-with-suffix walk-forward CV (López de Prado, *Advances in
  Financial ML*, Ch. 7). For fold `i`, the validation block is contiguous
  and both purge and embargo are applied:
    * **Purge** removes pre-val training positions whose forward target
      window `[t, t+h]` overlaps the val block.
    * **Embargo** removes the first `k` post-val training positions to
      neutralise serial correlation between val labels and immediately
      subsequent training labels. `k >= forward_horizon` is the usual rule.

The `locked_test` block is behind `read_locked_test(split, justification=...)`,
which always audit-logs and warns. Every `walk_forward_purged` call also
audit-logs — the trail becomes the record of `n_trials` when we deflate any
reported Sharpe later.
"""

from __future__ import annotations

import json
import logging
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.settings import BASE_DIR

AUDIT_LOG_PATH = BASE_DIR / "logs" / "split_audit.jsonl"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    wfoos: np.ndarray
    locked_test: np.ndarray


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray


# ---------- Split ----------------------------------------------------------


def make_split(
    dates: pd.DatetimeIndex,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    wfoos_frac: float = 0.15,
    locked_test_frac: float = 0.05,
) -> Split:
    """Split a sorted date index into four contiguous, disjoint positional blocks."""
    fracs = [train_frac, val_frac, wfoos_frac, locked_test_frac]
    if any(f < 0 for f in fracs):
        raise ValueError(f"fractions must be non-negative, got {fracs}")
    total = sum(fracs)
    if not 0.999 <= total <= 1.001:
        raise ValueError(f"fractions must sum to 1.0, got {total}")
    _require_monotonic_unique(dates)

    n = len(dates)
    train_end = int(round(n * train_frac))
    val_end = train_end + int(round(n * val_frac))
    wfoos_end = val_end + int(round(n * wfoos_frac))
    wfoos_end = min(wfoos_end, n)

    return Split(
        train=np.arange(0, train_end),
        val=np.arange(train_end, val_end),
        wfoos=np.arange(val_end, wfoos_end),
        locked_test=np.arange(wfoos_end, n),
    )


# ---------- Walk-forward CV ------------------------------------------------


def walk_forward_purged(
    dates: pd.DatetimeIndex,
    n_folds: int,
    forward_horizon: int,
    embargo: int,
    *,
    label: str,
    audit: bool = True,
) -> list[Fold]:
    """Expanding walk-forward CV with purge and embargo.

    `dates` is split into `n_folds + 1` fixed-size contiguous blocks; fold `i`
    uses block `i+1` as validation and the remaining positions (before and
    after) as training candidates. Purge and embargo are then applied to the
    training candidates.

    `label` is required and is written to the audit log so the number of
    walk-forward trials for a given research question can be reconstructed.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if forward_horizon < 0:
        raise ValueError(f"forward_horizon must be >= 0, got {forward_horizon}")
    if embargo < 0:
        raise ValueError(f"embargo must be >= 0, got {embargo}")
    if not label:
        raise ValueError("label is required — this call will be audit-logged")
    _require_monotonic_unique(dates)

    n = len(dates)
    block = n // (n_folds + 1)
    if block < 1:
        raise ValueError(f"n_folds={n_folds} too large for {n} observations")

    folds: list[Fold] = []
    for i in range(n_folds):
        val_start = (i + 1) * block
        val_end = (i + 2) * block
        val_idx = np.arange(val_start, val_end)

        pre_val = np.arange(0, val_start)
        post_val = np.arange(val_end, n)

        # Purge: pre-val positions whose target window [t, t+h] crosses val_start.
        keep_pre = pre_val + forward_horizon < val_start
        pre_val_purged = pre_val[keep_pre]

        # Embargo: drop first `embargo` post-val positions.
        post_val_embargoed = post_val[embargo:] if embargo < len(post_val) else post_val[:0]

        train_idx = np.concatenate([pre_val_purged, post_val_embargoed])

        assert np.intersect1d(train_idx, val_idx).size == 0, (
            f"fold {i}: train and val overlap — implementation bug"
        )
        folds.append(Fold(fold_id=i, train_idx=train_idx, val_idx=val_idx))

    if audit:
        _append_audit(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "walk_forward",
                "label": label,
                "n_folds": n_folds,
                "forward_horizon": forward_horizon,
                "embargo": embargo,
                "n_dates": n,
                "dates_start": str(dates[0].date()) if hasattr(dates[0], "date") else str(dates[0]),
                "dates_end": str(dates[-1].date()) if hasattr(dates[-1], "date") else str(dates[-1]),
            }
        )

    return folds


# ---------- Locked-test tripwire ------------------------------------------


def read_locked_test(split: Split, *, justification: str) -> np.ndarray:
    """Return the locked-test positional indices. This call is loud and audited.

    The locked_test block must remain untouched until every hyperparameter,
    feature, model, cost assumption, and portfolio rule is frozen. If this
    function is called more than once during the life of a research project,
    something is wrong.
    """
    if not justification:
        raise ValueError("justification is required to read locked_test")
    stack = traceback.format_stack(limit=8)
    _append_audit(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": "locked_test_read",
            "justification": justification,
            "n_positions": int(len(split.locked_test)),
            "caller_stack": [s.strip() for s in stack[:-1]],
        }
    )
    log.warning(
        "LOCKED_TEST read (justification=%r) — this should happen once, at the end of research.",
        justification,
    )
    return split.locked_test


# ---------- Internals -----------------------------------------------------


def _require_monotonic_unique(dates: pd.DatetimeIndex) -> None:
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError(f"dates must be pd.DatetimeIndex, got {type(dates).__name__}")
    if not dates.is_monotonic_increasing:
        raise ValueError("dates must be sorted ascending")
    if dates.has_duplicates:
        raise ValueError("dates must not contain duplicates")


def _append_audit(event: dict) -> None:
    path = _resolve_audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def _resolve_audit_path() -> Path:
    # Indirection so tests can monkeypatch AUDIT_LOG_PATH at module level.
    return AUDIT_LOG_PATH
