# Phase 3 — Factor Features and Sector-Neutral Transformations

Purpose: extend the Phase 2 feature set with classic factor signals
(momentum 12-1, beta, idiosyncratic vol) and cross-sectional / sector-
neutral transformations, plus López de Prado fractional differentiation
of price series. Retrain ridge and LightGBM on the enlarged feature set
and quantify whether the extension materially changes the Phase 2 result
(net Sharpe 0.75, borderline placebo significance, does not beat the
benchmark suite).

Fundamentals (P/E, ROE, quality, value, profitability) are deferred to
Phase 3.5 — they need PIT filing-date infrastructure that is a separate
effort.

Order below is build-order. Cross-references to ROADMAP §Phase 3 given
per task.

## Scope decisions (locked in)

- **Sector source**: Wikipedia S&P 500 constituents table (current
  snapshot). Sectors change rarely; we accept the "current sector for
  every historical row" approximation as a Phase 3 simplification.
  Delisted names not on Wikipedia get an "Unknown" bucket.
- **Beta / idio_vol benchmark**: SPY. Standard convention. Uses cached
  SPY data from Phase 1.C.
- **Fractional-diff calibration**: per-ticker minimum `d ∈ (0, 1)` at
  which the augmented Dickey-Fuller test rejects unit root at α=0.05
  on log-price. Cached per-ticker with the source snapshot.
- **Universe**: unchanged from Phase 1 (PIT S&P 500).
- **Target horizon**: unchanged (`TARGET_HORIZON = 20`).
- **Model comparison**: same 5-fold walk-forward, same 8-bps cost model
  as Phase 2, so numbers are directly comparable across phases.

## 3.A — Sector data snapshot

**Deliverables**
- `scripts/fetch_sp500_sectors.py`: one-off script fetching the S&P 500
  constituents table from Wikipedia and writing
  `configs/sp500_sectors.csv` (`ticker, gics_sector, gics_sub_industry`)
  with a header recording fetch date.
- `src/universe/sectors.py::load_sector_map() -> dict[str, str]`: returns
  a ticker → GICS sector dict. Tickers not in the snapshot map to
  `"Unknown"`. Cached via `lru_cache`.

**Acceptance**
- CSV has ~500 rows with 11 unique GICS sectors.
- Unit test: `load_sector_map()` returns a dict with `AAPL` = "Information
  Technology" (or the current mapping), `JPM` in "Financials", etc.
- Delisted-ticker query returns "Unknown" without raising.

---

## 3.B — Price-derived factor features

**Deliverables**
- Extend `src/features/price_volume.py`:
  * `momentum_12_1(prices)`: `log(P_{t-21} / P_{t-252})`. The canonical
    momentum feature — 12-month return skipping the most recent month.
  * `rolling_beta(prices, market_prices, lookback=60)`: coefficient of
    daily-return regression of each ticker on the market benchmark over
    a trailing window.
  * `idio_vol(prices, market_prices, lookback=60)`: annualised standard
    deviation of residuals from the same regression.
- Signal-decay 2.C already shows `momentum_12_1` has *negative* IC on
  this window (t=-2.9). We include it anyway; the model may learn the
  sign shift, and Phase 3.F will report whether it did.

**Acceptance**
- Each of the three features passes `assert_feature_lookback` on 300-
  day samples.
- Manual sanity: on a ticker that just tracks the market, beta ≈ 1 and
  idio_vol ≈ 0 (up to a small numerical tolerance).
- `momentum_12_1` at the end of a monotonic 300-day uptrend returns a
  positive value close to `log(P_end / P_end_minus_252)`.

**References:** ROADMAP §Phase 3 (Momentum, Beta, Volatility bullets).

---

## 3.C — Sector-neutral cross-sectional transformations

**Deliverables**
- `src/features/sector.py`:
  * `sector_neutral_rank(feature, sector_map)`: per-date per-sector
    percentile rank in [0, 1] across tickers in the same GICS sector.
    Tickers in the "Unknown" bucket get universe-wide rank as a
    fallback.
  * `sector_neutral_zscore(feature, sector_map)`: per-date per-sector
    z-score.
- Both integrate with the feature-matrix builder in 3.E — every raw
  feature gets a `sector_rank_<name>` and `sector_zscore_<name>`
  variant alongside the existing `xs_rank_<name>` / `xs_zscore_<name>`.

**Acceptance**
- Per-date per-sector mean of sector-neutral z-score is 0 (up to
  floating tolerance).
- Per-date per-sector mean of sector-neutral rank is 0.5 (or
  `(n+1)/(2n)` correction) within each sector.
- Sectors with fewer than 3 tickers on a date use universe fallback
  (sector-neutral is undefined with n=1-2).

**References:** ROADMAP §Phase 3 (Cross-sectional / relative transformations).

---

## 3.D — Fractional differentiation

**Deliverables**
- `src/features/frac_diff.py`:
  * `frac_diff_weights(d, threshold=1e-4)`: computes truncated binomial
    weights for a given `d`. Truncation at absolute weight `< threshold`
    keeps window size finite and bounded.
  * `frac_diff(series, d, threshold=1e-4)`: apply weights to produce a
    frac-diff series. Handles NaN at edges cleanly.
  * `calibrate_min_d(series, alpha=0.05, d_grid=None)`: find the
    smallest `d ∈ (0, 1)` at which the augmented Dickey-Fuller test on
    the frac-diff series rejects the unit-root null at level `alpha`.
    Default grid: 0.05 → 0.95 in 0.05 steps.
  * `frac_diff_log_price(prices, d_per_ticker)`: wide-format frac-diff
    of log-price per ticker at the ticker's calibrated `d`.
- Calibrated `d` per ticker cached at
  `configs/frac_diff_d.json` (frozen snapshot) — recomputation is
  expensive (ADF per ticker per `d` grid point), so we rebuild only when
  the universe changes.
- Feature added to matrix: `frac_diff_log_price_calibrated`.

**Acceptance**
- Weights sum to a finite value; first weight is 1.
- On a random-walk log-price (unit-root positive), `calibrate_min_d`
  returns a value in (0, 1) — the series becomes stationary at some
  fractional order.
- On an iid Gaussian series (already stationary), `calibrate_min_d`
  returns near 0 — no differentiation needed.
- `assert_feature_lookback` passes on `frac_diff_log_price` for a
  synthetic price series.

**References:** ROADMAP §Phase 3 (Fractional differentiation).

---

## 3.E — Integrate into feature matrix

**Deliverables**
- Extend `RAW_FEATURE_SPEC` in `src/features/build.py` with:
  * `momentum_12_1`, `rolling_beta_60`, `idio_vol_60`, `frac_diff_log_price_calibrated`.
- Update `build_feature_matrix` to emit **four** transforms per raw
  feature: raw + `xs_rank_` + `xs_zscore_` + `sector_rank_` + `sector_zscore_`.
  Actually: 5 versions total. Bump default column count roughly from
  40 → ~85 columns (17 raw features × 5).
- Cache key derived from an updated hash — full rebuild required on
  first Phase 3 run, subsequent calls hit cache.
- Optional flag `include_sector_neutral=False` for backward-compat
  tests.

**Acceptance**
- New feature matrix has 5 × N_raw columns (plus the noise tripwire
  when injected by scripts).
- Every new column passes `assert_feature_lookback` sample check.
- Existing 2.A/2.B build tests continue to pass (adjusted for column
  counts).

---

## 3.F — Retrain ridge + LightGBM, compare to Phase 2

**Deliverables**
- `scripts/smoke_phase3.py`: mirrors `smoke_phase2.py` structure. Same
  walk-forward, same target horizon, same cost model, same benchmark
  set, same placebo test — but on the Phase 3 feature matrix.
- `tests/test_smoke_phase3.py`: pytest that runs `run(verbose=False)`
  and asserts finite outputs; skips if features/cache not warmed.

**Acceptance**
- Script runs end-to-end.
- All numbers finite.
- Reports side-by-side comparison to Phase 2 results (from
  `docs/phase2_results.json` if we log Phase 2's `run()` output, or
  from a hardcoded reference table).
- Locked-test audit log still shows zero read events after this run.

---

## 3.G — Results write-up

**Deliverables**
- `docs/phase3_results.md`: one-page summary with
  * IC + bootstrap CI (ridge + LightGBM) at Phase 3 feature set
  * Portfolio Sharpe + CI + DSR + placebo percentile
  * Benchmark comparison table
  * Explicit statement:
    1. Did factor features improve on Phase 2? By how much?
    2. Which features carry the most importance? (In particular:
       does `momentum_12_1`'s Phase 2.C-observed negative-IC survive
       as an "inverted momentum" signal that LightGBM uses?)
    3. Did sector-neutral transforms add anything beyond universe-
       wide transforms?
    4. Did fractional differentiation help?
  * Decision on whether to invest in Phase 3.5 (fundamentals) next, or
    reconsider scope.

**Acceptance**
- Doc exists and answers each of the four questions above.

---

## Exit criteria for Phase 3

Phase 3 is done when:

1. All of 3.A–3.G are merged.
2. `uv run pytest` is green.
3. `configs/universe.csv` unchanged from Phase 1 (Phase 3 adds sectors
   and frac-diff `d` values as separate config files, not membership).
4. `logs/split_audit.jsonl` has zero `locked_test_read` events across
   the full project history.
5. `docs/phase3_results.md` documents the Phase 2 → Phase 3 delta and
   makes an explicit recommendation about Phase 3.5.

Only after that does Phase 3.5 (fundamentals) or an alternative
direction begin.

## Deferred to Phase 3.5 or later

- **Fundamentals** (P/E, P/B, EV/EBITDA, ROE, earnings stability,
  low leverage, gross profitability, ROA). Needs SEC EDGAR filing
  timestamps or SimFin PIT data. Phase 3.5 has its own plan doc.
- **Sector rotation as a feature** (relative sector momentum) — Phase 4+
  regime work.
- **Full factor-model residuals** (Fama-French 3/5-factor) — Phase 6
  ensembles or Phase 8 advanced distribution work.
- **Multi-timeframe consensus** (Phase 2.2 optional extension) — could
  slot in as Phase 3.5 experiment.
