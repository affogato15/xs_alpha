"""Assemble the full feature matrix from raw OHLCV and factor context.

Produces a long-format DataFrame indexed by `(date, ticker)` with one
column per feature. Each raw feature is optionally accompanied by:

- `xs_rank_<name>`     — cross-sectional (universe-wide) rank per date
- `xs_zscore_<name>`   — cross-sectional z-score per date
- `sector_rank_<name>` — per-date per-sector rank (universe fallback)
- `sector_zscore_<name>` — per-date per-sector z-score

The Phase 3 feature set adds four raw factors — `momentum_12_1`,
`rolling_beta_60`, `idio_vol_60`, `frac_diff_log_price_calibrated` — on
top of the Phase 2 set. Beta / idio_vol take SPY as the market benchmark;
frac-diff uses per-ticker calibrated d from `configs/frac_diff_d.json`.

The cache key hashes `RAW_FEATURE_SPEC`, the transform flags, and the
content of `sector_map` and `d_per_ticker` so any change auto-invalidates
the on-disk parquet.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.features.cross_section import cross_sectional_rank, cross_sectional_zscore
from src.features.frac_diff import frac_diff_log_price
from src.features.price_volume import (
    amihud_illiquidity,
    bollinger_position,
    distance_from_52w_high,
    idio_vol,
    log_return,
    momentum_12_1,
    realized_vol,
    return_kurt,
    return_skew,
    rolling_beta,
    rsi_like,
    volume_ratio,
)
from src.features.sector import sector_neutral_rank, sector_neutral_zscore
from src.settings import BASE_DIR

FEATURES_DIR = BASE_DIR / "data" / "features"

# Raw features. Each entry: name, function, kwargs, input kind.
RAW_FEATURE_SPEC: list[dict] = [
    # ---- Phase 2 base ----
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
    # ---- Phase 3 additions ----
    {"name": "momentum_12_1",    "fn": "momentum_12_1",          "kwargs": {}, "input": "prices"},
    {"name": "rolling_beta_60",  "fn": "rolling_beta",           "kwargs": {"lookback": 60}, "input": "prices_and_market"},
    {"name": "idio_vol_60",      "fn": "idio_vol",               "kwargs": {"lookback": 60}, "input": "prices_and_market"},
    {"name": "frac_diff_log_price_calibrated", "fn": "frac_diff_log_price", "kwargs": {}, "input": "prices_and_d_map"},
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
    "momentum_12_1": momentum_12_1,
    "rolling_beta": rolling_beta,
    "idio_vol": idio_vol,
    "frac_diff_log_price": frac_diff_log_price,
}

# Named subsets for ablation experiments (Phase 3.F).
PHASE_2_FEATURES = [
    "log_return_1", "log_return_5", "log_return_20", "log_return_60",
    "realized_vol_20", "realized_vol_60",
    "bollinger_20", "rsi_14", "volume_ratio_5_60",
    "dist_52w_high", "return_skew_60", "return_kurt_60",
    "amihud_illiq_20",
]
PHASE_3_FACTOR_FEATURES = PHASE_2_FEATURES + [
    "momentum_12_1", "rolling_beta_60", "idio_vol_60",
]
PHASE_3_FULL_FEATURES = PHASE_3_FACTOR_FEATURES + [
    "frac_diff_log_price_calibrated",
]


def _hash_dict(d: dict | None) -> str:
    if not d:
        return "none"
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]


def feature_spec_hash(
    include_cross_section: bool = True,
    include_sector_neutral: bool = False,
    sector_map: dict[str, str] | None = None,
    d_per_ticker: dict[str, float] | None = None,
    feature_names: list[str] | None = None,
) -> str:
    """Cache key covering raw spec + transform flags + external maps + subset."""
    payload = {
        "raw": RAW_FEATURE_SPEC,
        "features": sorted(feature_names) if feature_names is not None else None,
        "xs": include_cross_section,
        "sector_neutral": include_sector_neutral,
        "sector_hash": _hash_dict(sector_map) if include_sector_neutral else "off",
        "d_hash": _hash_dict(d_per_ticker),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]


def compute_raw_features(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    market_prices: pd.Series | None = None,
    d_per_ticker: dict[str, float] | None = None,
    feature_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute the raw features declared in RAW_FEATURE_SPEC.

    If `feature_names` is provided, only those raw features are computed
    (used by Phase 3.F ablations to reproduce Phase 2 baseline).
    """
    active_specs = RAW_FEATURE_SPEC
    if feature_names is not None:
        wanted = set(feature_names)
        active_specs = [s for s in RAW_FEATURE_SPEC if s["name"] in wanted]

    out: dict[str, pd.DataFrame] = {}
    for spec in active_specs:
        fn = _FN_TABLE[spec["fn"]]
        input_kind = spec["input"]
        if input_kind == "prices":
            out[spec["name"]] = fn(prices, **spec["kwargs"])
        elif input_kind == "volume":
            out[spec["name"]] = fn(volume, **spec["kwargs"])
        elif input_kind == "prices_and_volume":
            out[spec["name"]] = fn(prices, volume, **spec["kwargs"])
        elif input_kind == "prices_and_market":
            if market_prices is None:
                raise ValueError(f"feature {spec['name']!r} requires market_prices")
            out[spec["name"]] = fn(prices, market_prices, **spec["kwargs"])
        elif input_kind == "prices_and_d_map":
            if d_per_ticker is None:
                raise ValueError(f"feature {spec['name']!r} requires d_per_ticker")
            out[spec["name"]] = fn(prices, d_per_ticker, **spec["kwargs"])
        else:
            raise ValueError(f"unknown input kind {input_kind!r} in RAW_FEATURE_SPEC")
    return out


def build_feature_matrix(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    market_prices: pd.Series | None = None,
    sector_map: dict[str, str] | None = None,
    d_per_ticker: dict[str, float] | None = None,
    include_cross_section: bool = True,
    include_sector_neutral: bool = False,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Long-format feature matrix indexed by (date, ticker).

    Includes raw features plus cross-sectional and (optionally) sector-
    neutral transforms. `feature_names`, if provided, restricts the raw
    feature set to a named subset (see `PHASE_2_FEATURES`, `PHASE_3_*`
    constants).
    """
    raw = compute_raw_features(
        prices, volume,
        market_prices=market_prices, d_per_ticker=d_per_ticker,
        feature_names=feature_names,
    )

    frames: list[pd.DataFrame] = []
    for name, wide in raw.items():
        frames.append(wide.stack(future_stack=True).rename(name))
        if include_cross_section:
            frames.append(
                cross_sectional_rank(wide).stack(future_stack=True).rename(f"xs_rank_{name}")
            )
            frames.append(
                cross_sectional_zscore(wide).stack(future_stack=True).rename(f"xs_zscore_{name}")
            )
        if include_sector_neutral:
            if sector_map is None:
                raise ValueError("sector_map is required when include_sector_neutral=True")
            frames.append(
                sector_neutral_rank(wide, sector_map).stack(future_stack=True).rename(f"sector_rank_{name}")
            )
            frames.append(
                sector_neutral_zscore(wide, sector_map).stack(future_stack=True).rename(f"sector_zscore_{name}")
            )

    out = pd.concat(frames, axis=1)
    out.index = out.index.set_names(["date", "ticker"])
    return out.sort_index()


def cached_path(
    include_cross_section: bool = True,
    include_sector_neutral: bool = False,
    sector_map: dict[str, str] | None = None,
    d_per_ticker: dict[str, float] | None = None,
    feature_names: list[str] | None = None,
) -> Path:
    h = feature_spec_hash(
        include_cross_section=include_cross_section,
        include_sector_neutral=include_sector_neutral,
        sector_map=sector_map,
        d_per_ticker=d_per_ticker,
        feature_names=feature_names,
    )
    return FEATURES_DIR / f"matrix_{h}.parquet"


def load_or_build_feature_matrix(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    market_prices: pd.Series | None = None,
    sector_map: dict[str, str] | None = None,
    d_per_ticker: dict[str, float] | None = None,
    include_cross_section: bool = True,
    include_sector_neutral: bool = False,
    feature_names: list[str] | None = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    path = cached_path(
        include_cross_section, include_sector_neutral, sector_map, d_per_ticker, feature_names
    )
    if path.exists() and not force_rebuild:
        return pd.read_parquet(path)
    matrix = build_feature_matrix(
        prices, volume,
        market_prices=market_prices,
        sector_map=sector_map,
        d_per_ticker=d_per_ticker,
        include_cross_section=include_cross_section,
        include_sector_neutral=include_sector_neutral,
        feature_names=feature_names,
    )
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(path)
    return matrix
