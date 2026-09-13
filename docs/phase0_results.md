# Phase 0 — Results

Exit-criterion write-up (see `docs/phase0.md` §Exit criteria).

## Smoke test output

Run: `uv run python scripts/smoke_phase0.py`. Universe: 27 mega-cap prototype
tickers. Window: 2015-01-02 → 2026-09-11 (2940 trading days). Signal: past
21-day cross-sectional return. Target: forward 21-day return.

### Leakage tripwires

| Check | Result |
|---|---|
| `assert_feature_lookback` on the 21-day past-return signal | passes — signal is causal |
| `assert_noise_not_important` (correlation as importance) | passes: `|corr(signal, target)| ≈ 0.035`, noise `≈ 0.002` |
| `shuffle_target(within_date=True)` rank IC | +/-0.004 (real IC +0.006) — indistinguishable from zero |

### Walk-forward CV

`make_split(dates, 0.60, 0.20, 0.15, 0.05)` → train 1764, val 588, wfoos 441,
locked_test 147. Walk-forward on train ∪ val (2352 dates), `n_folds=5`,
`forward_horizon=21`, `embargo=21`, label `phase0_smoke`. Audit trail written
to `logs/split_audit.jsonl`. Fold IC:

| fold | n_val_dates | IC | t-stat |
|:---:|:---:|:---:|:---:|
| 0 | 392 | +0.033 | +2.57 |
| 1 | 392 | −0.067 | −5.60 |
| 2 | 392 | +0.086 | +6.01 |
| 3 | 392 | −0.037 | −2.72 |
| 4 | 392 | +0.046 | +3.28 |
| **mean** | — | **+0.012** | — |

Signs flip fold-to-fold — the 21-day return signal is not a stable
directional predictor across regimes. Aggregate is a rounding error above
zero.

### Portfolio (dev window: train ∪ val, 2331 days)

Monthly-rebalanced long top-decile (2-3 names each month), equal-weight.
Mean daily gross turnover ≈ 8.2%. Costs at defaults (5+1+2 = 8 bps of gross
turnover).

|              | Sharpe | Sortino | MDD |
|--------------|:---:|:---:|:---:|
| gross        | +1.39 | +2.07 | 48.5% |
| net-of-cost  | +1.34 | +1.99 | 48.6% |

Cost drag ≈ 0.05 in annualised Sharpe. Concentration in 2-3 names produces
the 48% max drawdown — this is expected for a top-decile portfolio on a
27-name universe.

### Benchmark comparison (dev window)

|              | ann_ret | ann_vol | sharpe | sortino | max_dd | calmar |
|--------------|:---:|:---:|:---:|:---:|:---:|:---:|
| strategy (net) | 0.459 | 0.322 | 1.34 | 1.99 | 0.486 | 0.945 |
| SPY | 0.124 | 0.179 | 0.74 | 1.03 | 0.337 | 0.367 |
| equal_weight | 0.219 | 0.186 | 1.16 | 1.64 | 0.340 | 0.643 |
| momentum_12_1 | 0.385 | 0.339 | 1.13 | 1.69 | 0.471 | 0.817 |
| low_vol | 0.113 | 0.146 | 0.81 | 1.15 | 0.253 | 0.447 |
| naive_blend | 0.213 | 0.185 | 1.14 | 1.62 | 0.330 | 0.645 |

**Do not interpret this table as alpha.** The prototype universe is a
hand-picked survivor set (see 0.G caveat), so absolute numbers are
structurally inflated for every strategy tested on it. The table's purpose
is to prove that `benchmark_report` runs and produces finite, comparable
numbers.

### Locked-test seal

`grep -c 'locked_test_read' logs/split_audit.jsonl` → **0**. The locked-test
block has never been read. If this file appears later without an explicit
justification recorded in the audit log, something is wrong.

## How each ROADMAP §Phase 0 concern is addressed

| ROADMAP concern | Where addressed |
|---|---|
| 0.1 Splits and validation hierarchy | `src/validation/splits.py::make_split` and `Split` dataclass. |
| 0.1a Purged / embargoed walk-forward | `src/validation/splits.py::walk_forward_purged`; unit tests for both purge and embargo geometry. |
| 0.2 Point-in-time universe | `src/universe/pit.py::get_universe(as_of)` with `in_date/out_date` gate. Real PIT membership deferred to Phase 1; the interface is ready. |
| 0.2 PIT fundamentals | Deferred to Phase 3.5. Phase 0 uses price/volume only. |
| 0.2 Corporate actions | `yfinance auto_adjust=True` handles splits/dividends; `validate_ohlcv` enforces monotonic dates, no NaN gaps, no future dates. |
| 0.3 Transaction costs | `src/costs/model.py` with spread + commission + slippage bps per unit gross turnover. Sensitivity-testable component-wise. |
| 0.3 Realistic execution timing | T+1 documented in `src/costs/model.py` module docstring. |
| 0.4 Metric suite | `src/metrics/`: rank_ic (with t-stat), top_decile_minus_universe, sharpe, sortino, calmar, max_drawdown, time_to_recovery, deflated_sharpe. |
| 0.5 Benchmark suite | `src/benchmarks/suite.py`: SPY, equal_weight, momentum_12_1, low_vol, naive_blend. `benchmark_report` for comparison tables. |
| 0.6 Random-noise feature | `src/leakage/checks.py::add_noise_feature` + `assert_noise_not_important`. |
| 0.6 Shuffled-target | `src/leakage/checks.py::shuffle_target` with optional `within_date=True` for cross-sectional targets. |
| 0.6 Feature-lookback audit | `src/leakage/checks.py::assert_feature_lookback` via truncation-invariance. |

## Test suite state

`uv run pytest` → 119 tests, all passing. Runtime ~5 seconds. One
integration test (`tests/test_smoke_phase0.py`) requires the OHLCV cache
populated; it skips otherwise.

## Deferred to later phases

- **Real PIT membership** — Phase 1 (Wikipedia S&P history + Kaggle
  delistings).
- **Universe extension to 500-1000 names** — Phase 1.
- **Point-in-time fundamentals** — Phase 3.5 (SEC EDGAR with filing dates).
- **Probabilistic forecasting (quantile boosting)** — Phase 5.
- **Meta-labeling** — Phase 5.1.
- **Options / IV features** — Phase 9.

## Known limitations of Phase 0

- **Prototype universe survivorship**: `configs/universe.csv` is a
  hand-picked list of 27 mega-caps that existed and did well 2015-2026. Any
  strategy tested on it is structurally biased upward. This is by design —
  fixing it is Phase 1's job. Numbers reported before Phase 1 completes
  should be treated as engineering sanity checks, not as evidence of edge.
- **Broker-specific costs** not modelled. Current cost model uses generic
  bps-of-turnover; per-trade minima (e.g. Trading 212's FINRA $0.01 min per
  sell) require a broker adapter, deferred to live-testing.
- **No fundamental features**. Phase 0 uses OHLCV only.
- **Walk-forward CV is expanding-with-suffix**, not purely rolling. Rolling
  window mode can be added if needed later.

## Phase 0 status: **DONE**
