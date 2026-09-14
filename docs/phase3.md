# Phase 3 — Factor Features and Sector-Neutral Transformations

Purpose: extend the Phase 2 feature set with classic factor signals
(momentum 12-1, beta, idiosyncratic vol) and cross-sectional / sector-
neutral transformations, plus López de Prado fractional differentiation
of price series. Retrain ridge and LightGBM on the enlarged feature set
via **controlled ablation** and quantify whether each factor family
provides **incremental economic value** over Phase 2's baseline and over
the simple factor benchmarks.

Fundamentals (P/E, ROE, quality, value, profitability) are deferred to
Phase 3.5 — they need PIT filing-date infrastructure that is a separate
effort.

**Phase 3 has been restructured after the Phase 2 review (see
`docs/phase2_results_review_recommendations.md`).** Three new
preparatory tasks (3.0, 3.1, 3.2) precede the feature-construction work
originally planned. The feature-integration step becomes an ablation
series rather than a single monolithic retrain, and acceptance is now
governed by Delta metrics against a fixed benchmark rather than
standalone statistical significance.

Order below is build-order. Cross-references to ROADMAP §Phase 3 given
per task.

## Scope decisions (locked in)

- **Sector source**: Wikipedia S&P 500 constituents table (current
  snapshot). Sectors change rarely; we accept the "current sector for
  every historical row" approximation as a Phase 3 simplification.
- **Beta / idio_vol benchmark**: SPY. Standard convention.
- **Fractional-diff calibration**: per-ticker minimum `d ∈ (0, 1)` at
  which augmented Dickey-Fuller rejects unit root at α=0.05.
- **Universe / target horizon**: unchanged (PIT S&P 500, h=20).
- **Model comparison protocol**: same 5-fold walk-forward and 8-bps
  cost model as Phase 2 so numbers are directly comparable.
- **Placebo iterations**: **200 minimum** for research-grade
  conclusions (Phase 2 used n=10-30 for smoke).
- **Acceptance gate**: Delta metric `U(model) − U(benchmark)` with 95%
  bootstrap CI that excludes zero — not standalone positive Sharpe or IC.

---

## 3.0 — Infrastructure: Delta metrics, trial registry, placebo defaults

Adopting review recommendations §2, §3, §4 as pre-phase infrastructure
so 3.B-3.F use them from the start.

**Deliverables**
- `src/metrics/bootstrap.py`
  * `block_bootstrap_delta_sharpe(returns_a, returns_b, ...)`: paired
    bootstrap of `Sharpe(a) − Sharpe(b)` over the same resample indices
    (preserves within-date correlation).
  * `block_bootstrap_delta_ic(preds_a, preds_b, targets, ...)`: paired
    bootstrap of `IC(a) − IC(b)` over resampled dates.
- `src/audit/trials.py`
  * `TrialRecord` dataclass: `trial_id, timestamp, phase, target_definition,
    horizon, feature_set_hash, model, model_params, portfolio_rule,
    primary_metric, secondary_metrics, reason_for_next_trial`.
  * `log_trial(record)`: append JSONL to `logs/trials.jsonl`.
  * `count_trials(filter_fn=None)`: read the log and count matching
    trials for later DSR `n_trials` inputs.
  * Integrated into `walk_forward_train_eval` and Phase 3 scripts.
- `src/metrics/placebo.py`
  * Default `n_iters=200` for research-grade output (smoke overrides
    with lower).

**Acceptance**
- Delta-Sharpe unit test: paired bootstrap on two identical return
  series produces a CI tight around zero.
- Delta-Sharpe unit test: two series where A dominates B (both
  Gaussian, but A has +0.5 mean bump) → 95% CI excludes zero on the
  positive side.
- Trial registry unit test: two trials logged, `count_trials()` returns
  2, filter by phase returns the correct subset.
- All existing 237 tests continue to pass.

**References:** Review §2, §3, §4.

---

## 3.1 — Momentum decile diagnostic

Investigate the Phase 2.C paradox before using `momentum_12_1` as a
feature: `IC(momentum_12_1, h=20) = −0.015 (t=−2.9)` while the momentum
benchmark portfolio has `Sharpe=0.96`. Standard rank IC is a *pooled*
metric; the portfolio benefit may live entirely in the top decile via a
non-linear payoff.

**Deliverables**
- `scripts/momentum_decile_analysis.py`: for `momentum_12_1` signal on
  the dev window, compute per-date decile bucketing (10 buckets by
  signal rank), then mean forward `h=20` excess return per decile with
  block-bootstrap 95% CI. Report:
  * Decile 1..10 mean excess return + CI
  * Time-subperiod stability: repeat by year
  * Comparison to a linear-IC prediction (if IC is negative, straight
    line should slope down; if payoff is decile-9/10-concentrated, we
    see a hockey-stick)
- `docs/phase3_momentum_decile.md`: report + interpretation.

**Acceptance**
- Script runs end-to-end.
- Decision recorded in the doc: **use `momentum_12_1` as-is / use
  inverted (`−momentum_12_1`) / omit / include with sector-neutralisation
  first**. This decision drives 3.B implementation.

**References:** Review §5.

---

## 3.2 — Factor attribution of Phase 2 LightGBM

Before adding explicit factor features, understand what the Phase 2
LightGBM already implicitly loads on. If it's mostly a repackaging of
momentum or low-vol, adding those as features gives diminishing
returns.

**Deliverables**
- `scripts/factor_attribution_phase2.py`: retrieve Phase 2 LightGBM
  OOS predictions (rerun `smoke_phase2.py` if needed), form top-decile
  portfolio, compute:
  * Return correlation vs SPY, equal_weight, momentum_12_1, low_vol
    (from Phase 1.G benchmark suite).
  * Holdings overlap at 10% top decile: `|Top_LGBM ∩ Top_Benchmark| /
    |Top_LGBM|` per month, averaged across dev window.
  * Simple attribution regression: `R_LGBM = α + β_M · R_M + β_MOM ·
    R_MOM + β_VOL · R_VOL + ε`. Report α with bootstrap CI.
- `docs/phase3_lgbm_attribution.md`.

**Acceptance**
- Script runs end-to-end.
- Doc answers: does LightGBM contain independent signal (α CI excludes
  zero after benchmark factors are regressed out) or is it a nonlinear
  factor approximation (attribution R² > 0.7)?

**References:** Review §6.

---

## 3.A — Sector data snapshot ✓ (already merged)

Committed as `a154e3e`. `configs/sp500_sectors.csv` + `src/universe/sectors.py`.

---

## 3.B — Price-derived factor features

**Deliverables**
- Extend `src/features/price_volume.py`:
  * `momentum_12_1(prices)`: `log(P_{t-21} / P_{t-252})`. Sign
    convention informed by 3.1 diagnostic.
  * `rolling_beta(prices, market_prices, lookback=60)`: rolling
    regression coefficient on SPY.
  * `idio_vol(prices, market_prices, lookback=60)`: annualised std of
    residuals from the same regression.
- Each feature gets `assert_feature_lookback` verification.

**Acceptance**
- Manual sanity checks on synthetic data (beta ≈ 1 on market tracker,
  idio_vol ≈ 0).
- `assert_feature_lookback` passes on 300-day samples.

**References:** ROADMAP §Phase 3 (Momentum, Beta, Volatility).

---

## 3.C — Sector-neutral cross-sectional transformations

**Deliverables**
- `src/features/sector.py`:
  * `sector_neutral_rank(feature, sector_map)`: per-date per-sector
    percentile rank. Sectors with < 3 tickers on a date fall back to
    universe-wide rank.
  * `sector_neutral_zscore(feature, sector_map)`: per-date per-sector
    z-score with same fallback.

**Acceptance**
- Per-date per-sector mean of sector-neutral zscore is 0 (float
  tolerance).
- Per-date per-sector mean of sector-neutral rank is `(n+1)/(2n)`.
- Sparse-sector fallback works without raising.

**References:** ROADMAP §Phase 3, Review §7 (ablation motivation).

---

## 3.D — Fractional differentiation

**Deliverables**
- `src/features/frac_diff.py`:
  * `frac_diff_weights(d, threshold=1e-4)`: truncated binomial weights.
  * `frac_diff(series, d, threshold=1e-4)`: apply weights → frac-diff
    series.
  * `calibrate_min_d(series, alpha=0.05)`: smallest `d ∈ (0, 1)` at
    which ADF rejects unit root.
  * `frac_diff_log_price(prices, d_per_ticker)`: wide-format frac-diff
    of log-price per ticker at its calibrated `d`.
- Calibrated `d` per ticker cached at `configs/frac_diff_d.json`.

**Acceptance**
- Weights are finite, first weight is 1.
- Random-walk log-price → `calibrate_min_d` returns a value in (0, 1).
- Already-stationary Gaussian series → `calibrate_min_d` returns near 0.
- `assert_feature_lookback` passes.

**References:** ROADMAP §Phase 3 (Fractional differentiation).

---

## 3.E — Feature matrix integration

**Deliverables**
- Extend `RAW_FEATURE_SPEC` in `src/features/build.py` with all new
  raw features from 3.B and 3.D.
- Update `build_feature_matrix` to emit 5 transforms per raw:
  raw + `xs_rank_` + `xs_zscore_` + `sector_rank_` + `sector_zscore_`.
  Optional flag `include_sector_neutral=False` for backward-compat.
- Cache key auto-invalidates on RAW_FEATURE_SPEC change.

**Acceptance**
- New feature matrix has 5 × N_raw columns.
- Every new column passes `assert_feature_lookback` sample check.
- Existing 2.A build tests continue to pass with adjusted column counts.

---

## 3.F — Ablation series (major restructure from original plan)

Rather than one monolithic retrain, run **four incremental experiments**
in sequence. Each adds one factor family on top of the previous, both
for ridge and LightGBM. Report Delta metrics vs baseline and vs fixed
benchmark set at every step.

**Ablation steps**

| Step | Feature set | Delta vs |
|------|-------------|----------|
| A0 | Phase 2 baseline (13 raw × 3 = 40 features + noise) | (reference) |
| A1 | A0 + `momentum_12_1`, `beta`, `idio_vol` | A0 |
| A2 | A1 with sector-neutral transforms added | A1 |
| A3 | A2 + `frac_diff_log_price` | A2 |

**Deliverables**
- `scripts/ablation_phase3.py`: iterates the four steps, runs walk-
  forward CV for ridge + LightGBM at each, forms portfolios, computes
  Delta IC / Delta Sharpe / Delta Calmar with paired bootstrap CI vs
  both baseline (A0) and fixed factor benchmarks (SPY, equal_weight,
  momentum_12_1, low_vol, naive_blend).
- Each experiment logged as a `TrialRecord` in `logs/trials.jsonl`.
- Placebo test at n_iters=200 for the final step (A3).
- Full report table with:
  * Aggregate IC + 95% CI per step
  * Net Sharpe + 95% CI per step
  * Delta IC vs A0 with CI
  * Delta Sharpe vs A0 with CI
  * Delta Sharpe vs momentum_12_1 with CI (economic-value gate)
  * Turnover, placebo percentile (final step only)

**Acceptance**
- Script runs end-to-end.
- Every metric finite.
- Locked-test audit log still shows zero read events.
- `logs/trials.jsonl` has 8 new entries (4 steps × 2 models).

**References:** Review §7 (ablation), §8 (Delta as acceptance).

---

## 3.G — Phase 3 close-out

**Deliverables**
- `docs/phase3_results.md`: research-grade summary with
  * Scoreboard table (per Review §10 format).
  * Ablation table (per 3.F).
  * Explicit answers to:
    1. Did any factor family produce `Delta Sharpe > 0` with 95% CI
       excluding zero?
    2. Did any factor family produce `Delta Sharpe > 0` vs
       `momentum_12_1` benchmark (the strongest naive competitor)?
    3. Did sector-neutral transforms add measurable value on top of
       universe-wide transforms?
    4. Did fractional differentiation help?
    5. Did `momentum_12_1` survive its Phase 2.C-observed sign
       inversion, and if so how did the model use it?
  * Recommendation on Phase 3.5 (fundamentals) or an alternative direction
    based on §9 philosophy (don't auto-escalate to Transformers).

**Acceptance**
- Doc exists and answers each of the five questions.
- Scoreboard format matches the Phase 2 review recommendation.
- Locked-test audit log has zero `locked_test_read` events.

---

## Exit criteria for Phase 3

Phase 3 is done when:

1. All of 3.0–3.G are merged.
2. `uv run pytest` is green.
3. `configs/universe.csv` unchanged from Phase 1.
4. `logs/split_audit.jsonl` has zero `locked_test_read` events across
   the full project history.
5. `logs/trials.jsonl` has ≥ 8 Phase 3 trial records (4 ablation × 2
   models).
6. `docs/phase3_results.md` documents the ablation table with Delta
   metrics + CIs and makes an explicit acceptance-based statement on
   each factor family.

Only after that does Phase 3.5 (fundamentals) begin, or an alternative
direction based on the Review §9 principle.

## Deferred to Phase 3.5 or later

- **Fundamentals** (P/E, P/B, EV/EBITDA, ROE, earnings stability, low
  leverage, gross profitability, ROA). Needs SEC EDGAR filing
  timestamps or SimFin PIT data. Phase 3.5 has its own plan doc.
- **ML risk/weighting layer** (Review §9 alternative direction): use
  factor blend to decide *what* to own, ML to decide *how much*.
  Interesting alternative if Phase 3 factor features fail acceptance.
- **Multi-timeframe consensus** (ROADMAP Phase 2.2).
- **Full factor-model residuals** (Fama-French 3/5-factor) — Phase 6
  ensembles or Phase 8 advanced distribution.
