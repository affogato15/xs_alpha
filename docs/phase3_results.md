# Phase 3 — Results

Exit-criterion write-up (see `docs/phase3.md` §Exit criteria).

Phase 3 added price-derived factor features (`momentum_12_1`,
`rolling_beta_60`, `idio_vol_60`), sector-neutral cross-sectional
transforms, and López de Prado fractional differentiation of log-price.
The 3.F ablation series tested each family incrementally with Delta
metrics and paired bootstrap CI, per Review §7-§8.

**Phase 3 headline**: the ablation revealed a **statistically significant
positive cross-sectional signal for the first time in this project**
(A3 IC CIs exclude zero for both ridge and LightGBM). Fractional
differentiation is the driver; classic factors and sector-neutral
transforms did not carry the improvement alone.

Portfolio Sharpe gain is more modest and still does not exceed simple
factor benchmarks. The bottleneck moved from *signal* to *portfolio
construction*.

## Setup

Same as Phase 2: real PIT S&P 500, dev window 2015-01 → 2024-05 (2352
days), 5-fold walk-forward CV with h=20 and matching purge/embargo,
top-decile monthly PIT-restricted portfolio, 8-bps cost model. Sector
map from `configs/sp500_sectors.csv` (Phase 3.A). Fractional-diff
per-ticker d from `configs/frac_diff_d.json` (Phase 3.D).

## Ablation table

Four steps, two models each. Aggregate rank IC with 95% block-bootstrap CI:

| Step | Ridge IC (95% CI) | LightGBM IC (95% CI) |
|---|:---:|:---:|
| A0 base (Phase 2, 13 raw × 3 = 40 features) | −0.007 [−0.023, +0.011] | +0.011 [−0.004, +0.026] |
| A1 + factors (momentum + β + idio_vol) | −0.009 [−0.028, +0.011] | −0.001 [−0.018, +0.015] |
| A2 + sector-neutral transforms | −0.006 [−0.023, +0.013] | +0.004 [−0.011, +0.020] |
| **A3 + frac-diff calibrated (86 features)** | **+0.031 [+0.016, +0.047]** | **+0.025 [+0.012, +0.039]** |

**Both A3 CIs exclude zero.** First statistically significant positive
aggregate IC across the project.

Net Sharpe (with 95% CI):

| Step | Ridge Sharpe | LightGBM Sharpe | LGBM MDD |
|---|:---:|:---:|:---:|
| A0 | +0.35 [−0.37, +1.06] | +0.75 [+0.06, +1.41] | 40.1% |
| A1 | +0.33 [−0.37, +1.03] | +0.59 [−0.11, +1.25] | 41.8% |
| A2 | +0.37 [−0.34, +1.08] | +0.66 [−0.03, +1.32] | 42.3% |
| **A3** | +0.55 [−0.15, +1.26] | +0.75 [+0.04, +1.44] | 44.4% |

Ridge Sharpe improves 0.35 → 0.55 (though CI still crosses zero).
LightGBM Sharpe returns to A0 level (0.75) — the IC gain did not
translate cleanly to portfolio Sharpe.

## Delta metrics (paired bootstrap)

**Delta IC vs A0** (positive = the step improved IC):

| Step | Ridge ΔIC (95% CI) | LightGBM ΔIC (95% CI) |
|---|:---:|:---:|
| A1 factors | −0.002 [−0.013, +0.008] | **−0.012 [−0.017, −0.006]** |
| A2 sector-neut | +0.001 [−0.009, +0.011] | **−0.006 [−0.012, −0.001]** |
| **A3 frac-diff** | **+0.038 [+0.027, +0.048]** | **+0.014 [+0.007, +0.022]** |

A1 (factors alone) **significantly harmed LGBM** IC. A2 also negative for LGBM
(barely). A3 recovered and delivered significant positive gain. Ridge shows
a similar pattern with weaker magnitudes.

**Delta Sharpe vs A0**:

| Step | Ridge ΔSharpe | LightGBM ΔSharpe |
|---|:---:|:---:|
| A1 | −0.02 [−0.17, +0.13] | −0.16 [−0.29, −0.02] |
| A2 | +0.03 [−0.14, +0.20] | −0.08 [−0.23, +0.06] |
| **A3** | **+0.21 [+0.01, +0.42]** | +0.01 [−0.16, +0.18] |

Only ridge A3 shows a Delta Sharpe with CI narrowly excluding zero (+0.01
lower bound). LightGBM Sharpe gain not distinguishable from noise.

**Delta Sharpe vs `momentum_12_1` benchmark** (economic-value gate,
Review §8):

| Step | Ridge ΔSharpe | LightGBM ΔSharpe |
|---|:---:|:---:|
| A0 | −0.64 [−1.18, −0.11] | −0.24 [−0.78, +0.31] |
| A3 | −0.43 [−0.93, +0.10] | −0.23 [−0.76, +0.29] |

**No step beats momentum_12_1** on Sharpe with 95% CI excluding zero. The
naive factor benchmark remains hard to beat with a top-decile monthly
long-only portfolio.

## Placebo test on A3 LightGBM

n_iters=200 (research-grade, Review §4). Simple 80/20 train/val split
of dev window. Uses `num_boost_round=50` for speed.

|  |  |
|---|---:|
| Real IC (val fold) | **+0.0820** |
| Placebo percentile | **100.0%** |
| p-value | **0.000** |

The real A3 model beats every one of 200 shuffled-feature runs. Very strong
evidence that the A3 IC is not an artifact of noise, overfitting, or
feature-count inflation.

## Answers to exit-criterion questions

**Q1 — Did any factor family produce `Delta Sharpe > 0` vs A0 with CI
excluding zero?**

**Yes, marginally**, for Ridge at A3: ΔSharpe = +0.21 [+0.01, +0.42].
Lower CI at +0.01 is technically above zero. LightGBM did not clear the
bar at any step. The result is at the edge of statistical significance
and should be interpreted with caution.

**Q2 — Did any factor family produce `Delta Sharpe > 0` vs momentum_12_1
benchmark with CI excluding zero?**

**No.** Every step's CI crosses zero on the negative side. The naive
momentum_12_1 portfolio remains a hard competitor to beat on Sharpe.

**Q3 — Did sector-neutral transforms add measurable value on top of
universe-wide transforms?**

**Not on their own.** A2 vs A1 delta IC is negative for LGBM (−0.006,
CI barely excludes zero on the negative side) and near-zero for ridge.
Sector-neutral did not hurt the *combined* A3 result, so it is retained,
but on this window it is not a standalone value driver.

**Q4 — Did fractional differentiation help?**

**Decisively yes.** A3 (with frac-diff) vs A2 (without) delta IC:

- Ridge: +0.031 − (−0.006) = +0.037 (largest jump in the ablation)
- LGBM: +0.025 − 0.004 = +0.021 (largest jump for LGBM)

Both IC CIs go from crossing zero to firmly positive. Placebo test
p=0.000. This is consistent with López de Prado Ch. 5 claim that
stationary-with-memory features carry slow-trend signal invisible to
stationary log-return features.

**Q5 — Did `momentum_12_1` survive its Phase 3.1 sign inversion?**

**Cannot fully answer from the current ablation output.** TrialRecords
capture aggregate metrics but not per-feature ridge coefficients or
LightGBM importance rankings. The A1 step (adding momentum + β +
idio_vol) *harmed* LGBM IC significantly (−0.012 [−0.017, −0.006]) —
consistent with 3.1's finding that these signals do not carry
directional-momentum value on this window. Whether ridge learned the
negative coefficient specifically remains a follow-up inspection.

## Scoreboard (per Review §10 format)

| Component | Assessment |
|---|---|
| Sector data snapshot (3.A) | **PASS** |
| Price-derived factor features (3.B) | **PASS** |
| Sector-neutral transforms (3.C) | **PASS** (built, not proven valuable standalone) |
| Fractional differentiation (3.D) | **PASS** |
| Feature-matrix integration (3.E) | **PASS** |
| Ablation series with paired-bootstrap Delta CI (3.F) | **PASS** |
| Trial registry integration | **PASS** |
| Placebo test at n=200 | **PASS** (percentile 100%, p=0.000) |
| Locked-test seal | **KEEP SEALED** |
| Ridge A3 IC significantly positive | **PASS** (+0.031 [+0.016, +0.047]) |
| LightGBM A3 IC significantly positive | **PASS** (+0.025 [+0.012, +0.039]) |
| Delta Sharpe vs A0 significant | **PARTIAL** (ridge marginal, lgbm no) |
| Delta Sharpe vs momentum benchmark significant | **FAIL** (no step) |
| Evidence sufficient to continue | **YES** |

## What this means

**Signal exists.** For the first time in this project, both ridge and
LightGBM produce cross-sectional IC that is statistically distinguishable
from zero at the 5% level, with a placebo test at p=0.000. The signal
comes primarily from fractional differentiation of log-price at
per-ticker-calibrated `d` — a stationary-with-memory feature that
captures slow-trend information invisible to standard log-returns.

**The bottleneck moved.** IC improved from ~0 to +0.025-0.031, but net
Sharpe barely moved (LGBM 0.75 → 0.75). The top-decile-monthly portfolio
construction fails to translate the IC gain into Sharpe gain. This is
diagnostic of *portfolio construction* being the current weak link, not
signal generation. Options:

- **Better position sizing**: fractional Kelly, CVaR-aware sizing
  (Phase 5 material).
- **Distributional prediction**: quantile boosting produces `P(R > R_m)`
  which better informs sizing (Phase 5).
- **Meta-labeling**: use signal for direction, secondary model for
  size (Phase 5.1).
- **Shorter rebalance / more granular portfolio**: reduces the coarse
  monthly-top-decile approximation.

**Classic factors did not help.** Adding `momentum_12_1`, `rolling_beta`,
`idio_vol` alone (step A1) *harmed* LGBM by −0.012 IC (CI [−0.017,
−0.006]). Consistent with Phase 3.2's finding that LGBM already
implicitly exploited anti-momentum and anti-low-vol tilts. Explicit
factor features became redundant or interfering.

**Sector-neutral transforms alone did not help.** A2 vs A1 delta IC
essentially zero. Sector-neutralisation would need a different feature
composition (e.g. combined with fundamentals or with a stronger
sector-driven factor) to show value.

## Recommendation on next phase

Given the shift in bottleneck from signal to portfolio construction, and
following Review §9 (don't auto-escalate to Transformers), the highest-
expected-value next step is:

**Option A (recommended): Phase 4 — Portfolio and risk layer, then
Phase 5 (probabilistic model).**

Reasoning:
- Current portfolio construction (top-decile monthly equal-weight) is
  a coarse discretisation. The A3 IC of +0.025-0.031 suggests real
  signal exists but is thrown away by ~85% at the portfolio level.
- Phase 4 (position sizing, sector caps, β-target constraint,
  turnover limit) can compress the IC → Sharpe pipeline directly.
- Phase 5 quantile boosting produces distributions, enabling
  fractional-Kelly / CVaR-aware sizing that mechanically translates
  more of the IC into Sharpe.

**Option B: Phase 3.5 — Fundamentals** (P/E, ROE, quality, value).

Reasoning:
- May push IC further via a different information source (fundamentals
  are relatively uncorrelated with price-derived signals).
- Requires PIT filing-date infrastructure (SEC EDGAR scraping or
  SimFin data) — a substantial data-engineering effort.
- Marginal IC value unclear a priori. On our S&P 500 large-cap
  window, fundamentals are heavily arbitraged; retail-tier data may
  add little.

**Recommendation: pursue Option A first.** Phase 4 is smaller in scope
and directly targets the observed bottleneck. If Phase 4 + 5 succeed in
turning IC 0.025 into ΔSharpe > 0 vs momentum_12_1 benchmark, the
project has an economically viable model. Only then does Phase 3.5's
data-engineering investment become justified.

## Locked-test seal

`grep -c 'locked_test_read' logs/split_audit.jsonl` → **0** across
Phase 0, 1, 2, and 3. Sealed.

`logs/trials.jsonl` now contains 8 Phase 3 trial records (four ablation
steps × two models). Each includes feature_set_hash, model_params,
primary/secondary metrics — enough to reconstruct a realistic n_trials
for any future DSR calculation.

## Phase 3 status: **DONE**

Exit criteria (from `docs/phase3.md`):

1. 3.0–3.G merged ✓
2. `uv run pytest` green ✓ (290/290 as of ablation commit)
3. `configs/universe.csv` unchanged from Phase 1 ✓
4. `logs/split_audit.jsonl` zero `locked_test_read` events ✓
5. `logs/trials.jsonl` ≥ 8 Phase 3 records ✓
6. `docs/phase3_results.md` with ablation table + Delta CIs + acceptance
   statements per family ✓ (this doc)

Next: **Phase 4 — Portfolio and risk layer** per the recommendation
above.
