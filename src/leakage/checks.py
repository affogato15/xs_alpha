"""Leakage sanity checks.

Three mechanical tripwires that make silent data leakage loud:

- `add_noise_feature` + `assert_noise_not_important` — inject a column of pure
  Gaussian noise. Any legitimate feature-importance ranking must put this
  column below the top-K. If it lands in the top, the training loop, target
  computation, or feature engineering is polluted.

- `shuffle_target` — random permutation of the target. After shuffling, a
  correctly implemented pipeline should score at chance (rank IC ~ 0, DSR
  low). If it still shows edge, features encode the target directly.

- `assert_feature_lookback` — for a feature function `f(data) -> Series`,
  verify that `f(data)[t] == f(data[:t])[t]` on sampled timestamps. Any
  discrepancy means `f` at time `t` used observations from `t+k, k > 0`.

These are utilities meant to be wired into the standard test run. Cheap and
load-bearing — the failure mode they prevent (silently trusting a leaked
Sharpe) is expensive.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

NOISE_COLUMN = "__leakage_noise__"


# ---------- Noise feature ------------------------------------------------


def add_noise_feature(
    X: pd.DataFrame,
    seed: int = 0,
    name: str = NOISE_COLUMN,
) -> pd.DataFrame:
    """Return a copy of `X` with an extra `N(0, 1)` column appended."""
    if name in X.columns:
        raise ValueError(f"column {name!r} is already present")
    rng = np.random.default_rng(seed)
    out = X.copy()
    out[name] = rng.standard_normal(len(X))
    return out


def assert_noise_not_important(
    importances: pd.Series,
    top_k: int = 5,
    noise_name: str = NOISE_COLUMN,
) -> None:
    """Assert the noise column is **not** in the top-`top_k` most important.

    `importances` is a `pd.Series` indexed by feature name; higher values are
    more important. Signed importances are compared by magnitude.
    """
    if noise_name not in importances.index:
        raise ValueError(
            f"noise column {noise_name!r} not in importances — "
            f"add it via `add_noise_feature` first"
        )
    ranked = importances.abs().sort_values(ascending=False)
    top = ranked.head(top_k).index
    if noise_name in top:
        rank = int(ranked.index.get_loc(noise_name)) + 1
        raise AssertionError(
            f"noise column {noise_name!r} ranked #{rank} out of "
            f"{len(ranked)} (should be far below top-{top_k}) — "
            f"training loop or feature set likely leaks"
        )


# ---------- Target shuffle -----------------------------------------------


def shuffle_target(
    y: pd.Series,
    seed: int = 0,
    within_date: bool = False,
) -> pd.Series:
    """Random permutation of target values.

    `within_date=True` requires a `(date, ticker)` MultiIndex and permutes
    only the ticker labels within each date, preserving per-date
    distributions but destroying cross-sectional signal.
    """
    rng = np.random.default_rng(seed)
    if not within_date:
        return pd.Series(rng.permutation(y.to_numpy()), index=y.index, name=y.name)

    if not isinstance(y.index, pd.MultiIndex) or y.index.nlevels < 2:
        raise ValueError(
            "within_date=True requires a MultiIndex with a `date` level"
        )
    parts = []
    for _, chunk in y.groupby(level=0):
        shuffled = rng.permutation(chunk.to_numpy())
        parts.append(pd.Series(shuffled, index=chunk.index, name=y.name))
    return pd.concat(parts).reindex(y.index)


# ---------- Feature lookback audit ---------------------------------------


def assert_feature_lookback(
    feature_fn: Callable[[pd.DataFrame], pd.Series],
    data: pd.DataFrame,
    timestamps: Sequence | None = None,
    n_samples: int = 10,
    atol: float = 1e-9,
) -> None:
    """Assert `feature_fn(data)[t] == feature_fn(data.loc[:t])[t]` for sampled
    timestamps.

    A feature that uses only past data is invariant to truncating the input
    at `t`. If truncation changes its value at `t`, the feature reads data
    from `t+k, k > 0` — that is, from the future.

    `feature_fn` must accept `data` and return a `pd.Series`. The Series may
    be indexed by the same index as `data` (single-level time series) or by
    a MultiIndex whose first level matches `data.index` (cross-sectional).
    """
    if timestamps is None:
        if isinstance(data.index, pd.MultiIndex):
            outer = data.index.get_level_values(0).unique().sort_values()
        else:
            outer = data.index
        n = min(n_samples, max(1, len(outer) - 1))
        step = max(1, len(outer) // (n + 1))
        timestamps = list(outer[step::step][:n])
    if not timestamps:
        raise ValueError("no timestamps to check; data is too short")

    full = feature_fn(data)
    if not isinstance(full, pd.Series):
        raise TypeError(f"feature_fn must return pd.Series, got {type(full).__name__}")

    for t in timestamps:
        truncated_input = data.loc[:t]
        truncated = feature_fn(truncated_input)

        try:
            full_val = _select_at_date(full, t)
            trunc_val = _select_at_date(truncated, t)
        except KeyError:
            continue  # feature undefined at t on the truncated slice — allowed

        _assert_equal_at_t(full_val, trunc_val, t=t, atol=atol)


def _select_at_date(s: pd.Series, t):
    """Extract feature value(s) at date `t` from a possibly-MultiIndexed Series."""
    if isinstance(s.index, pd.MultiIndex):
        return s.xs(t, level=0)
    return s.loc[t]


def _assert_equal_at_t(full_val, trunc_val, *, t, atol: float) -> None:
    if isinstance(full_val, pd.Series):
        aligned_full, aligned_trunc = full_val.align(trunc_val, join="inner")
        if len(aligned_full) == 0:
            return
        # NaN in one but not the other is a mismatch (future data was needed
        # to fill it). Both NaN is fine.
        mismatch_nan = aligned_full.isna() ^ aligned_trunc.isna()
        if mismatch_nan.any():
            offenders = aligned_full.index[mismatch_nan].tolist()
            raise AssertionError(
                f"feature_fn NaN mismatch at {t}: {offenders[:5]}"
            )
        if not np.allclose(
            aligned_full.to_numpy(),
            aligned_trunc.to_numpy(),
            atol=atol,
            equal_nan=True,
        ):
            diff = (aligned_full - aligned_trunc).abs()
            max_diff = float(diff.max(skipna=True))
            raise AssertionError(
                f"feature_fn uses future data at {t}: "
                f"max |full - truncated| = {max_diff}"
            )
        return

    if pd.isna(full_val) and pd.isna(trunc_val):
        return
    if not np.isclose(full_val, trunc_val, atol=atol, equal_nan=True):
        raise AssertionError(
            f"feature_fn uses future data at {t}: "
            f"full={full_val}, truncated={trunc_val}"
        )
