"""Assemble the full feature matrix from raw OHLCV.

Produces a long-format DataFrame indexed by `(date, ticker)` with one
column per feature. Cross-sectional rank and z-score variants of each raw
feature are appended as `xs_rank_<name>` and `xs_zscore_<name>` columns.

The feature specification is a static dict at module scope — hashing it
gives a stable identifier so the on-disk cache invalidates automatically
when features change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.features.cross_section import cross_sectional_rank, cross_sectional_zscore
from src.features.price_volume import (
    amihud_illiquidity,
    bollinger_position,
    distance_from_52w_high,
    log_return,
    realized_vol,
    return_kurt,
    return_skew,
    rsi_like,
    volume_ratio,
)
from src.settings import BASE_DIR

FEATURES_DIR = BASE_DIR / "data" / "features"

# Raw features to compute.
# Each entry: name, function, kwargs, input in {"prices", "volume", "prices_and_volume"}.
RAW_FEATURE_SPEC: list[dict] = [
    {"name": "log_return_1",     "fn": "log_return",             "kwargs": {"horizon": 1},   "input": "prices"},
    {"name": "log_return_5",     "fn": "log_return",             "kwargs": {"horizon": 5},   "input": "prices"},
    {"name": "log_return_20",    "fn": "log_return",             "kwargs": {"horizon": 20},  "input": "prices"},
    {"name": "log_return_60",    "fn": "log_return",             "kwargs": {"horizon": 60},  "input": "prices"},
    {"name": "realized_vol_20",  "fn": "realized_vol",           "kwargs": {"lookback": 20}, "input": "prices"},
    {"name": "realized_vol_60",  "fn": "realized_vol",           "kwargs": {"lookback": 60}, "input": "prices"},
    {"name": "bollinger_20",     "fn": "bollinger_position",     "kwargs": {"lookback": 20}, "input": "prices"},
    {"name": "rsi_14",           "fn": "rsi_like",               "kwargs": {"lookback": 14}, "input": "prices"},
    {"name": "volume_ratio_5_60","fn": "volume_ratio",           "kwargs": {"short": 5, "long": 60}, "input": "volume"},
    {"name": "dist_52w_high",    "fn": "distance_from_52w_high", "kwargs": {"lookback": 252}, "input": "prices"},
    {"name": "return_skew_60",   "fn": "return_skew",            "kwargs": {"lookback": 60}, "input": "prices"},
    {"name": "return_kurt_60",   "fn": "return_kurt",            "kwargs": {"lookback": 60}, "input": "prices"},
    {"name": "amihud_illiq_20",  "fn": "amihud_illiquidity",     "kwargs": {"lookback": 20}, "input": "prices_and_volume"},
]

_FN_TABLE = {
    "log_return": log_return,
    "realized_vol": realized_vol,
    "bollinger_position": bollinger_position,
    "rsi_like": rsi_like,
    "volume_ratio": volume_ratio,
    "distance_from_52w_high": distance_from_52w_high,
    "return_skew": return_skew,
    "return_kurt": return_kurt,
    "amihud_illiquidity": amihud_illiquidity,
}


def feature_spec_hash() -> str:
    """Stable 8-char hash of `RAW_FEATURE_SPEC` for cache invalidation."""
    payload = json.dumps(RAW_FEATURE_SPEC, sort_keys=True).encode()
    return hashlib.sha1(payload).hexdigest()[:8]


def compute_raw_features(
    prices: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Compute all raw features from wide prices + volume."""
    out: dict[str, pd.DataFrame] = {}
    for spec in RAW_FEATURE_SPEC:
        fn = _FN_TABLE[spec["fn"]]
        input_kind = spec["input"]
        if input_kind == "prices":
            args = (prices,)
        elif input_kind == "volume":
            args = (volume,)
        elif input_kind == "prices_and_volume":
            args = (prices, volume)
        else:
            raise ValueError(f"unknown input kind {input_kind!r} in RAW_FEATURE_SPEC")
        out[spec["name"]] = fn(*args, **spec["kwargs"])
    return out


def build_feature_matrix(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    include_cross_section: bool = True,
) -> pd.DataFrame:
    """Long-format feature matrix indexed by (date, ticker).

    Columns: one per raw feature, plus `xs_rank_<name>` and `xs_zscore_<name>`
    when `include_cross_section=True`.
    """
    raw = compute_raw_features(prices, volume)

    frames: list[pd.DataFrame] = []
    for name, wide in raw.items():
        frames.append(wide.stack(future_stack=True).rename(name))
        if include_cross_section:
            frames.append(
                cross_sectional_rank(wide)
                .stack(future_stack=True)
                .rename(f"xs_rank_{name}")
            )
            frames.append(
                cross_sectional_zscore(wide)
                .stack(future_stack=True)
                .rename(f"xs_zscore_{name}")
            )

    out = pd.concat(frames, axis=1)
    out.index = out.index.set_names(["date", "ticker"])
    return out.sort_index()


def cached_path() -> Path:
    return FEATURES_DIR / f"matrix_{feature_spec_hash()}.parquet"


def load_or_build_feature_matrix(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Return the cached matrix if fresh, otherwise recompute and cache.

    The cache key is derived from `RAW_FEATURE_SPEC`; changing any feature
    formula bumps the hash and forces a rebuild on the next call.
    """
    path = cached_path()
    if path.exists() and not force_rebuild:
        return pd.read_parquet(path)
    matrix = build_feature_matrix(prices, volume)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(path)
    return matrix
