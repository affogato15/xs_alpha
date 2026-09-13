# Phase 0 — Honest Research Framework

Purpose: build the infrastructure that makes any later modelling result trustworthy. Nothing in later phases means anything if data is survivorship-biased, splits are leaky, or a "test set" has been inspected during selection.

Order below is build-order, not the numbering used in `ROADMAP.md` §Phase 0.

Cross-reference to ROADMAP subsections is given in each task.

---

## 0.A — Repo infrastructure

Bootstrap the project so subsequent tasks have a stable place to land.

**Deliverables**
- `pyproject.toml` with pinned bounds for: `pandas`, `numpy`, `pyarrow`, `yfinance`, `xgboost`, `lightgbm`, `scipy`, `colorlog`; `pytest` in a `[dependency-groups] dev` (PEP 735).
- `uv.lock` committed to guarantee reproducible environments.
- `src/` package layout with a working import (`python -c "import src"` succeeds).
- `tests/` directory with one trivial passing test.
- `.gitignore` covering data caches, virtualenv, `.pytest_cache`, IDE files.
- Optional: `data/` directory reserved for parquet caches, gitignored.

**Acceptance**
- `uv sync` succeeds in a clean checkout and materialises `.venv/`.
- `uv run pytest` passes.
- Python version pinned to `>=3.12,<3.14` (avoids the pyarrow / xgboost wheel gap on 3.14).

---

## 0.B — Data ingestion and storage

Fetch and cache OHLCV. Ensure returns are adjusted for splits and dividends consistently and reproducibly.

**Deliverables**
- `src/data/ohlcv.py` (or similar): function to fetch OHLCV for a list of tickers over a date range and persist to parquet.
- Adjusted-price handling: single documented convention (e.g. `Adj Close` from yfinance → compute `log_return` from adjusted series).
- Cache layer: repeat calls with same args hit disk, not the network.
- Basic invariants:
  - no NaN inside a ticker's active range;
  - dates are strictly monotonic per ticker;
  - no future-dated rows relative to run time.

**Acceptance**
- Given a small ticker list (e.g. 5 names) and a 2-year window, one function call produces a parquet file with all invariants passing.
- Second call with identical args reads cache and does not hit the network.

**References:** ROADMAP §0.2 (corporate actions bullet).

---

## 0.C — PIT universe skeleton

Universe membership at time `t` must reflect what was investable at time `t`, not today's survivors. Full historical membership data is a Phase 1 concern; here we build the skeleton so that when data arrives, plugging it in is a one-file change.

**Deliverables**
- `src/universe/pit.py`: interface `get_universe(as_of: date) -> list[ticker]`.
- Prototype implementation returning a **fixed** small list (e.g. current top-100 by market cap) with a clear `# TODO: replace with true PIT membership` marker.
- Acceptance-test skeleton that asserts: for any two dates `d1 < d2`, no ticker is silently dropped without a delisting reason. This test will pass trivially for the fixed prototype but will fail meaningfully once historical membership is wired.

**Acceptance**
- `get_universe(some_date)` returns a deterministic list.
- Test file exists asserting the future correctness contract, even if it is trivially satisfied for now.

**References:** ROADMAP §0.2 (universe membership PIT).

---

## 0.D — Splits + purged/embargoed walk-forward CV

The core validation primitive. Without this, any reported OOS metric is inflated.

**Deliverables**
- `src/validation/splits.py`:
  - `train_val_wfoos_test_split(dates, ...) -> Split` returning the four disjoint index sets.
  - `walk_forward_purged(dates, n_folds, purge, embargo, forward_horizon) -> Iterable[Fold]` implementing López de Prado Ch. 7:
    - **Purge:** for each fold, drop training rows whose target window `[t, t+h]` overlaps the validation window.
    - **Embargo:** additionally drop `k ≥ h` rows immediately after the validation window on the training side.
- Locked test set: a single flag `LOCKED_TEST` marks the block. Any code path that reads it must log the read (this is the honesty tripwire).
- Split log: a JSONL file where every fold used for a hyperparameter decision is recorded — this becomes the audit trail.

**Acceptance**
- Unit test: given synthetic dates, `walk_forward_purged` returns folds where the training set contains no observation with target window overlapping the validation set.
- Unit test: embargo of `k` days removes the `k` observations immediately after each validation window from the training side.
- Attempting to read `LOCKED_TEST` produces a log entry with timestamp and stack trace context.

**References:** ROADMAP §0.1, §0.1a.

---

## 0.E — Metric suite

Metrics appropriate for a cross-sectional ranking system. Classification accuracy is not one of them.

**Deliverables**
- `src/metrics/`:
  - `rank_ic(preds, targets) -> float` (Spearman correlation, cross-sectional per date, then averaged across dates; report both mean and t-stat).
  - `top_decile_minus_universe(preds, targets) -> float` — return of long-top-decile minus universe mean.
  - `sharpe(returns) -> float`, `sortino`, `calmar`, `max_drawdown`, `time_to_recovery`.
  - `deflated_sharpe(sharpe, n_trials, skew, kurt, n_obs) -> float` — DSR utility per López de Prado.
  - (Deferred to Phase 5: pinball loss, CRPS, coverage calibration — noted but not implemented.)

**Acceptance**
- Unit tests with hand-computable inputs verify each metric returns the expected value.
- DSR test: given a known Sharpe, `n_trials`, and Gaussian moments, output matches the closed-form DSR.

**References:** ROADMAP §0.4.

---

## 0.F — Transaction cost model

Any backtest without explicit costs is optimistic. Model spread, commission, and slippage separately so each can be sensitivity-tested.

**Deliverables**
- `src/costs/`:
  - `apply_costs(trades, spread_bps, commission_bps, slippage_bps) -> trades_with_cost` — subtracts cost per turnover unit.
  - Default parameter set documented (e.g. mega-cap US equity: 5 bps spread + 1 bps commission + 2 bps slippage).
- Execution timing convention: signals are computed on close of day `t`, positions are entered at open of day `t+1`. Documented in a module docstring.

**Acceptance**
- Unit test: a 100% turnover trade with defaults produces the expected total drag.
- Unit test: zero turnover produces zero cost.

**References:** ROADMAP §0.3.

---

## 0.G — Benchmark suite

Every reported experiment must be compared against a fixed set of benchmarks — otherwise "beats SPY" is meaningless when the universe drifted or when a simple momentum portfolio beats it too.

**Deliverables**
- `src/benchmarks/`:
  - `spy(dates)` — SPY total return.
  - `equal_weight(universe, dates)` — universe equal-weighted.
  - `momentum_12_1(universe, dates)` — long top decile by 12-1 month excess return.
  - `low_vol(universe, dates)` — long bottom quintile by rolling volatility.
  - `naive_blend(universe, dates)` — equal-weight of the four above.
- One reporting function that, given portfolio returns and dates, prints or logs a table of the strategy vs each benchmark on the metrics from 0.E.

**Acceptance**
- Given a trivial strategy (e.g. equal-weight of universe), the reporting function outputs a table showing near-zero excess return vs `equal_weight` benchmark.

**References:** ROADMAP §0.5.

---

## 0.H — Leakage sanity checks

Mechanical, automatable checks that must run as part of every pipeline change. Cheap and load-bearing.

**Deliverables**
- `src/leakage/`:
  - `add_noise_feature(X)` — appends a `N(0,1)` column. Downstream test asserts it does not appear in top-K by importance.
  - `shuffle_target(y)` — returns a permutation of `y`. Downstream test asserts training with shuffled `y` produces IC statistically indistinguishable from zero.
  - `assert_feature_lookback(feature_fn, timestamps)` — pytest helper asserting that `feature_fn` at time `t` does not read `data[t+k]` for any `k > 0`.
- These are utilities, not one-shot scripts — they get wired into the standard test run.

**Acceptance**
- `pytest` runs all three checks against a toy dataset and passes.
- Deliberately introducing a leak (e.g. `feature_t = target_t`) makes the shuffled-target test fail.

**References:** ROADMAP §0.6.

---

## 0.I — End-to-end smoke

Prove the components in 0.A–0.H compose. A trivial predictor is fine — the goal is not signal, it is wiring.

**Deliverables**
- `scripts/smoke_phase0.py` or a pytest integration test:
  - fetch OHLCV for the PIT-skeleton universe over ~3 years;
  - compute a trivial cross-sectional signal (`score_{i,t} = R_{i, t-21 → t}`);
  - run purged walk-forward CV;
  - evaluate rank IC, top-decile-minus-universe, Sharpe (with 0.F costs applied);
  - compare against 0.G benchmarks;
  - run 0.H leakage checks against the feature set.
- Output: a printed or logged report table.

**Acceptance**
- Script/test runs end-to-end without error.
- Report shows finite numbers for every metric and benchmark.
- Leakage checks all pass (they should — the trivial feature is lookback-safe).

---

## Exit criteria for Phase 0

Phase 0 is done when:

1. All of 0.A–0.I are merged.
2. The smoke test in 0.I runs green on CI or `pytest` locally.
3. `LOCKED_TEST` has never been read (audit log empty except for tests).
4. A one-page write-up in `docs/phase0_results.md` summarises: what the smoke test reported, and how each of the ROADMAP §Phase 0 concerns is addressed.

Only after that does Phase 1 (universe extension to 500–1,000 names, real PIT membership) begin.
