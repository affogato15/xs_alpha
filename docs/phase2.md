# Phase 2 — Cross-sectional Baseline Model

Purpose: build the first honest cross-sectional model on the real PIT S&P
500 universe. Objective is not alpha — it is establishing (a) baseline
floor and ceiling numbers for ridge vs LightGBM on price/volume features,
(b) whether any measurable signal exists at all in this feature set, and
(c) a signal-decay curve that fixes the target horizon for later phases.

Every choice in this phase is scoped to be **as simple as possible while
still being honest**. Fundamentals, quantile/probabilistic modelling,
meta-labeling, ensembles, and factor features (momentum/quality/value)
are all deferred to Phase 3+.

Order below is build-order. Cross-references to ROADMAP §Phase 2 given
per task.

## Scope decisions (locked in)

- **Universe**: real PIT S&P 500 from Phase 1 (`configs/universe.csv`,
  ~500 members at any date, ~770 union across window).
- **Features**: price/volume-derived only. No fundamentals (Phase 3.5),
  no options (Phase 9), no sentiment (never).
- **Target**: forward `h`-day excess return
  `y_{i,t} = R_{i, t→t+h} − R_{universe_mean, t→t+h}`. Raw magnitude, not
  cross-sectional rank. Rank is kept as an alternative experiment inside
  2.E if regression MSE looks pathological.
- **Model set**: ridge (baseline floor) + LightGBM regression (workhorse).
  XGBoost or a ranking-loss variant of LightGBM are optional experiments
  inside 2.E, not required.
- **Portfolio**: long-only top decile, equal-weighted, monthly rebalance.
  Costs applied via Phase 0.F defaults (8 bps of gross turnover). No
  shorting until Phase 4+.
- **Validation**: purged/embargoed walk-forward from Phase 0.D on
  `train + val`. `wfoos` is inspected at most once at the end of
  Phase 2 for the final Sharpe. `locked_test` remains sealed.

---

## 2.A — Feature engineering (price/volume)

Compute a small, deliberately-narrow set of price/volume-derived features
per `(date, ticker)`. The point is not breadth — it is a clean baseline
that Phase 3 can meaningfully compare against.

**Deliverables**
- `src/features/price_volume.py` with functions producing wide
  `(date × ticker)` DataFrames:
  * `log_returns(prices, horizons=[1, 5, 20, 60])`
  * `realized_vol(prices, lookbacks=[20, 60])` — annualised std of log returns
  * `bollinger_position(prices, lookback=20)` — z-score of price vs rolling
    mean/std
  * `rsi_like(prices, lookback=14)` — up-days fraction, no exponential
    smoothing (simpler than classic RSI)
  * `volume_ratio(volume, short=5, long=60)` — recent vs long-run mean
  * `cross_sectional_rank(feature)` and `cross_sectional_zscore(feature)`
    — per-date normalisers
- `src/features/build.py::build_feature_matrix(prices, volume) -> DataFrame`
  returning a long-format `(date, ticker) → features` DataFrame with all
  raw + cross-sectionally-transformed columns.
- Cache to `data/features/*.parquet`, keyed by feature-set hash so a
  feature-formula change invalidates the cache automatically.

**Acceptance**
- Every feature passes `assert_feature_lookback` on a 200-day sample.
- `build_feature_matrix` on the real universe over 2015-2026 produces a
  DataFrame with ~1M+ rows and no NaN in the active tenure of each
  ticker (features may have leading NaN during their lookback warmup —
  that's fine and will be handled by dropping incomplete rows before
  training).
- Cross-sectional rank/zscore features have mean ≈ 0.5 (rank) or ≈ 0
  (zscore) on every date — sanity check for the normalisation.

**References:** ROADMAP §Phase 2 (predictor input).

---

## 2.B — Multi-horizon target construction

Build the forward excess return target at several horizons in parallel so
2.C can pick the one that actually carries signal.

**Deliverables**
- `src/features/targets.py::forward_excess_return(prices, horizon,
  universe_mean_returns=None) -> DataFrame`. Default `universe_mean_returns`
  is a per-date equal-weight average of the PIT-active names — the "universe
  benchmark" used by the ranking framing.
- Precompute targets for `h ∈ {1, 5, 10, 20, 40, 60, 120}` and cache them.
- Alignment: a row `(i, t)` has a valid target iff (a) ticker `i` is in
  PIT membership on `t`, (b) ticker `i` has data on both `t` and `t+h`,
  (c) at least 10 other PIT members have data on `t+h` (otherwise the
  universe mean is unstable).

**Acceptance**
- For `h=21`, target series over the full window has >1M non-NaN rows.
- Per-date cross-sectional mean of `y_{i,t}` is ≈ 0 (by construction of
  the excess-vs-universe-mean framing) — sanity check.
- `assert_feature_lookback` **must fail** on the target function (this is
  a forward-looking quantity by definition) — a *positive* test that the
  audit tool is correctly identifying non-causal outputs.

**References:** ROADMAP §Phase 2 (target).

---

## 2.C — Signal-decay analysis

Cheap experiment that must precede choosing `target_period` for the main
model. Measures rank IC as a function of forward horizon.

**Deliverables**
- `scripts/signal_decay.py`: for each `h ∈ {1, 5, 10, 20, 40, 60, 120}`,
  compute cross-sectional rank IC between a naive signal set (say, `-1 ×
  past_21d_return` as a short-term-reversal bet, plus 12-1 momentum, plus
  20-day realized volatility as low-vol) and forward excess return of that
  horizon.
- Report table: horizon × signal → mean IC and t-stat, computed on the
  `train ∪ val` window only (`locked_test` untouched).
- Write conclusion in `docs/phase2_signal_decay.md`: which horizon carries
  most signal, whether decay is monotonic, and pick `TARGET_HORIZON` as a
  constant used by 2.D-onwards.

**Acceptance**
- Table has 7 horizons × 3+ signals, all finite.
- IC(h=21) for `-1 × past_21d_return` on the real PIT universe reproduces
  the ~-0.013 result already seen in `scripts/smoke_phase1.py`
  (positive when the signal is reversal).
- A `TARGET_HORIZON` constant is committed and referenced by later tasks.

**References:** ROADMAP §Phase 2.1 (signal decay analysis).

---

## 2.D — Ridge baseline

Cheap linear floor. If ridge produces zero IC on the feature set, either
the features have no signal or something in the pipeline is broken.
Either way, LightGBM won't rescue you.

**Deliverables**
- `src/models/ridge.py::train_ridge(X_train, y_train, alpha=1.0) -> Model`
  wrapper around `sklearn.linear_model.Ridge`. Standardises features
  (fit mean/std on train, apply to val/test). Includes `add_noise_feature`
  from Phase 0.H by default so `assert_noise_not_important` runs
  post-hoc.
- `scripts/train_ridge_wfcv.py`: walk-forward CV on `train + val`, with
  purge/embargo matched to `TARGET_HORIZON`, `label="phase2_ridge_wfcv"`.
  Report per-fold IC, aggregate mean IC + t-stat.
- Feature-importance-like reporting: standardised coefficient magnitudes,
  with the noise column expected to be near-bottom.

**Acceptance**
- All folds run without errors on the real universe.
- Aggregate rank IC is finite; bootstrap CI computed via 2.F.
- `assert_noise_not_important(coef_magnitudes)` passes (noise coefficient
  is not in the top-5 by magnitude).
- Split-audit log records the walk-forward call under
  `label="phase2_ridge_wfcv"`.

**References:** ROADMAP §Phase 2 (ridge/lasso baseline).

---

## 2.E — LightGBM regression

Main model. GBM handles interactions and nonlinearity, doesn't require
feature standardisation, is robust to outliers. Regression loss (L2)
first — ranking loss is a bonus experiment.

**Deliverables**
- `src/models/lightgbm_regression.py::train_lgbm(X_train, y_train,
  X_val=None, y_val=None, params=...) -> Model`.
  Default `params` documented and conservative: `num_leaves=31`,
  `learning_rate=0.05`, `min_data_in_leaf=200`, `feature_fraction=0.8`,
  `bagging_fraction=0.8`, `bagging_freq=5`, `n_estimators=1000`, early
  stopping on val with `patience=50`. All choices are documented so
  hyperparameter changes are visible in diffs.
- `scripts/train_lgbm_wfcv.py`: walk-forward CV mirroring 2.D. Same
  `TARGET_HORIZON`, purge, embargo. `label="phase2_lgbm_wfcv"`.
- Optional experiment inside 2.E: LightGBM with `objective="rank_xendcg"`
  or LambdaRank — kept out of the acceptance criteria; report separately
  if run.
- Feature importance ranking (LightGBM's split-based importance) with
  `add_noise_feature` sanity check.

**Acceptance**
- All folds train and predict; no OOM or hyperparameter-search accidents.
- `assert_noise_not_important` on split-based importance passes.
- Aggregate rank IC beats ridge OR is within CI (LightGBM shouldn't be
  materially worse; if it is, features probably need nonlinearity that
  ridge somehow captured — investigate rather than accept).
- Deflated Sharpe reported for the top-decile portfolio net of costs,
  using the empirically-observed `sr_variance` across walk-forward folds
  as the DSR input (not the pessimistic default).

**References:** ROADMAP §Phase 2 (LightGBM/XGBoost).

---

## 2.F — Bootstrap CI + placebo-strategy test (metric infrastructure)

Two Monte-Carlo-flavoured infrastructure additions that make Phase 2's
numbers publishable:

**Deliverables**
- `src/metrics/bootstrap.py`
  * `block_bootstrap_sharpe(returns, n_iters=10000, block_len=5) ->
    BootstrapResult(mean, ci_low, ci_high, se)`. Uses moving-block
    resampling to preserve autocorrelation.
  * Same for `block_bootstrap_ic(preds, targets)` — resample dates (not
    (date, ticker) pairs) so cross-sectional structure per date is
    preserved.
  * Integrate into `benchmark_report`: when `bootstrap=True`, replace
    scalar Sharpe with `sharpe [ci_low, ci_high]`.
- `src/metrics/placebo.py::placebo_strategy_test(train_model_fn,
  X_train, y_train, X_val, y_val, n_iters=100) -> PlaceboResult(real,
  distribution, percentile)`. Shuffle feature columns, retrain,
  compute strategy Sharpe. Compare real strategy Sharpe against
  distribution.

**Acceptance**
- Unit tests: bootstrap CI on synthetic Gaussian returns matches the
  analytic Sharpe standard-error formula within tolerance.
- Placebo test on a **known-null** feature set (pure noise) reports
  percentile between 40 and 60 (the real strategy is *not* better than
  the placebo distribution). Placebo test on a **known-signal** setup
  reports percentile > 95.

**References:** derived from Phase 0.6 (leakage sanity checks) extended
to strategy-level.

---

## 2.G — Phase 2 end-to-end smoke and results

Real-data smoke tying ridge, LightGBM, bootstrap CI, and placebo into a
single report. Frozen `smoke_phase0.py` / `smoke_phase1.py` remain for
comparison — add `scripts/smoke_phase2.py`.

**Deliverables**
- `scripts/smoke_phase2.py`: builds feature matrix, walk-forward CV on
  ridge and LightGBM at the chosen `TARGET_HORIZON`, forms top-decile
  monthly portfolio for each model, applies costs, computes bootstrap CI
  around net Sharpe, runs placebo-strategy test, and prints a full
  comparison table:

  ```
  Model  |  IC  |  Sharpe [95% CI]  |  DSR  |  Placebo %ile  |  vs benchmarks
  ridge  |
  lgbm   |
  ```

- `tests/test_smoke_phase2.py` mirroring `test_smoke_phase0.py`: skips
  if features/cache unavailable, asserts all outputs finite.
- `docs/phase2_results.md`: one-page write-up with the table, honest
  discussion of what the numbers mean, and a decision on whether
  Phase 3 (factor features) is likely to help. If IC is essentially
  zero on price/volume alone, that's a legitimate result — not a
  failure.

**Acceptance**
- Script runs end-to-end; every metric finite.
- Bootstrap CI on ridge and LightGBM Sharpe reported.
- Placebo percentile reported.
- Locked-test audit log still shows zero read events after this run.

---

## Exit criteria for Phase 2

Phase 2 is done when:

1. All of 2.A–2.G are merged.
2. `uv run pytest` is green.
3. `configs/universe.csv` is unchanged (still Phase 1's PIT table).
4. `logs/split_audit.jsonl` has zero `locked_test_read` events across
   the full project history.
5. `docs/phase2_results.md` reports ridge and LightGBM Sharpe with
   bootstrap CI, placebo percentile, and DSR — and makes an explicit
   statement about whether price/volume features carry measurable
   signal on this universe.
6. `TARGET_HORIZON` is a committed constant in `src/features/targets.py`
   (or similar) with a comment referring to the signal-decay result.

Only after that does Phase 3 (factor features — momentum, quality, value,
low-vol) begin.

## Deferred to Phase 3+ or later

- **Fundamentals** (P/E, P/B, ROE, quality) — Phase 3.5.
- **Meta-labeling** (López de Prado Ch. 3) — Phase 5.1.
- **Quantile boosting / probabilistic distribution outputs** — Phase 5.
- **Kelly / risk-aware sizing** — Phase 5 (once distribution exists).
- **Ensembles** — Phase 6.
- **HMM / regime features** — Phase 7.
- **Fractional differentiation of price features** — Phase 3.
- **Signals from options-implied vol** — Phase 9.
