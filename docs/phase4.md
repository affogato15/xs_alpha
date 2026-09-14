# Phase 4 — Portfolio and Risk Layer

Purpose: convert the Phase 3 A3 signal (`IC = +0.025 [+0.012, +0.039]`)
into an actual portfolio whose Sharpe beats the `momentum_12_1`
benchmark. Phase 3 established that a real signal exists but the top-
decile-monthly equal-weight portfolio loses most of the IC on its way
to Sharpe. Phase 4 attacks that conversion problem directly.

Model retraining is **out of scope**. Phase 4 works on the frozen A3
LightGBM OOS predictions from Phase 3.F. Every experiment differs only
in the portfolio-construction layer.

Ordered subtasks below. Cross-references to ROADMAP §Phase 4 given per
task.

## Scope decisions (locked in)

- **Signal**: fixed A3 LightGBM OOS predictions from Phase 3.F. No
  model retraining in Phase 4.
- **Long-only main effort**, long-short as a bonus experiment in 4.F
  (per ROADMAP: "Only add shorting after long-only shows meaningful
  OOS alpha").
- **Rebalance frequencies**: monthly AND weekly, both in the 4.E
  ablation.
- **Constraints step-by-step**: add one constraint at a time in the
  4.E optimizer ablation so we can identify which one carries value.
- **Optimizer**: `cvxpy` (industry-standard convex QP), `clarabel`
  solver.
- **Universe / target / cost model**: unchanged from Phase 3 (PIT
  S&P 500, h=20 target, 8-bps gross-turnover cost).
- **Acceptance gate**: `Delta Sharpe > 0` with 95% CI excluding zero
  vs BOTH `momentum_12_1` benchmark AND the M0 equal-weight-monthly
  baseline. Following Review §8 economic-value framing.

## 4.0 — IC → Sharpe attribution

Before building anything new, decompose *where* the current top-decile-
monthly setup loses the IC. Three axes: (a) top-decile discretisation
vs continuous scoring, (b) monthly vs weekly rebalance, (c) equal-
weight vs prediction-weighted.

**Deliverables**
- `scripts/ic_to_sharpe_attribution.py`: on the A3 LGBM predictions,
  compute realised Sharpe for six configurations:
  - top-10 EW / monthly (M0 baseline)
  - top-10 EW / weekly
  - top-30 EW / monthly
  - top-10 prediction-weighted / monthly
  - continuous prediction-weighted / monthly
  - continuous prediction-weighted / weekly
- `docs/phase4_attribution.md` with the table and interpretation:
  which axis contributes most to the IC → Sharpe gap?

**Acceptance**
- Table populated with net Sharpe + CI per configuration.
- Doc identifies the leading contribution (discretisation, timing, or
  weight scheme).

## 4.A — Position sizing primitives (no optimizer)

Simple weight schemes that don't need a solver. All are pure functions
from a wide `(date × ticker)` prediction matrix (and optional vol
matrix) to wide weights.

**Deliverables**
- `src/portfolio/sizing.py`:
  * `equal_weight_top_frac(score, top_frac=0.1)` — current baseline
  * `inverse_vol_top_frac(score, vol, top_frac=0.1)` — top decile
    weighted ∝ 1/σ
  * `prediction_weighted_top_frac(score, top_frac=0.1)` — weight ∝
    (score − threshold), normalised to sum to 1
  * `pred_x_invvol_top_frac(score, vol, top_frac=0.1)` — combination
  * All monthly-rebalanced with `shift(1)` so signals aren't used on
    the day they were formed (T+1 execution)

**Acceptance**
- Each function tested on a small synthetic case with expected weights.
- Weight sums per active date equal 1.0 (float tolerance).
- PIT-membership filter applied at each rebalance.
- `assert_feature_lookback` on the score-computation wrappers (trivial
  since sizing is pointwise).

## 4.B — Constraint primitives

Pure functions that take a proposed weight vector and clip / adjust it
to satisfy a constraint.

**Deliverables**
- `src/portfolio/constraints.py`:
  * `cap_single_name(weights, max_weight=0.05)` — clip and renormalise
  * `cap_by_sector(weights, sector_map, max_sector_frac=0.25)` — clip
    per-sector total, then per-name within sector, renormalise
  * `limit_turnover(prev_weights, target_weights, max_turnover=0.30)`
    — partial rebalance if gross turnover exceeds the cap: move
    fraction of the way to target proportional to the allowed budget
  * `beta_neutralize(weights, betas, target_beta=1.0, tolerance=0.2)`
    — scale market exposure to hit the target within tolerance
    (mostly a diagnostic; enforced hard in the optimizer)

**Acceptance**
- Unit tests per constraint on synthetic inputs.
- Idempotency: applying a constraint twice equals applying it once.
- Renormalisation preserves `sum(weights) = 1`.

## 4.C — Portfolio optimizer

Convex QP: maximise expected excess return subject to portfolio
constraints. Solved via `cvxpy`.

**Deliverables**
- `pyproject.toml`: add `cvxpy>=1.5,<2` and `clarabel>=0.7,<1`.
- `src/portfolio/optimizer.py`:
  * `mean_variance_solve(predictions, sigmas, betas, sector_map,
    prev_weights, config)`: returns weight vector for one date.
    Objective: `max Σ w_i · pred_i`.
    Constraints, all optional via `config`:
      - `sum(w) = 1`, `w ≥ 0` (long-only)
      - `w_i ≤ max_weight` (single-name concentration)
      - `Σ_{i ∈ S} w_i ≤ max_sector_frac` for each sector S
      - `|Σ w_i · β_i − β_target| ≤ β_tol`
      - `Σ w_i · σ_i^2 ≤ σ_max^2` (approx portfolio vol, ignoring
        correlations — a Phase 4 simplification)
      - `Σ |w_i − prev_w_i| ≤ 2 · max_turnover` (L1 turnover)
  * `PortfolioConfig` dataclass with defaults matching the acceptance
    gate: max_weight=0.05, max_sector_frac=0.25, β_target=1.0,
    β_tol=0.2, σ_max=0.25 (annualised), max_turnover=0.30.
  * Batch runner over rebalance dates that produces a wide weight
    DataFrame.

**Acceptance**
- Solver runs on 50-name × 12-month synthetic problem in < 5s per date
  with all constraints active.
- Weights satisfy all constraints within numerical tolerance on
  synthetic tests.
- On infeasible constraint sets (e.g. `max_weight < 1/n`), returns
  best-effort with a warning rather than crashing.

## 4.D — Backtest scaffold refactor

Right now portfolio construction is inline in each script (`smoke_
phase2.py`, `smoke_phase1.py`, `ablation_phase3.py` all have their
own `_monthly_top_decile_weights_pit`). Factor this out.

**Deliverables**
- `src/portfolio/backtest.py`:
  * `run_portfolio_backtest(prices, weights, cost_config, dev_dates)
    -> BacktestResult(gross, net, turnover, weights)` — single entry
    point for any weight-assignment method.
  * `BacktestResult` dataclass with returns, turnover, and weights
    trajectory.
- Migrate all callers to use `run_portfolio_backtest`. Delete the
  three ~30-line duplicates.

**Acceptance**
- `smoke_phase1.py`, `smoke_phase2.py`, `ablation_phase3.py`, and
  Phase 4 scripts all call the same primitive.
- All existing tests continue to pass (numerical equivalence with
  the old inline logic).

## 4.E — Portfolio-construction ablation

Fixed A3 signal + fixed universe + fixed dev window. Vary only the
weight-assignment method. Two axes tested:

**Axis 1 — Sizing method × rebalance frequency**

| Method | Monthly | Weekly |
|---|:---:|:---:|
| M0: EW top-10 (Phase 3 baseline) | ✓ | ✓ |
| M1: inverse-vol top-10 | ✓ | ✓ |
| M2: prediction-weighted top-10 | ✓ | ✓ |
| M3: pred × invvol top-10 | ✓ | ✓ |
| M4: MV optimizer, unconstrained | ✓ | ✓ |
| M5: MV optimizer, all constraints | ✓ | ✓ |

12 experiments, all on the same A3 predictions.

**Axis 2 — Constraint-by-constraint incremental (winner from Axis 1)**

Take the best method from Axis 1 and add constraints one at a time:

- C0: no constraints
- C1: + max_weight = 5%
- C2: + sector_cap = 25%
- C3: + β_target = 1.0 ± 0.2
- C4: + σ_max = 25% annualised
- C5: + turnover_cap = 30% / month

6 additional experiments, all on the same signal and sizing method.

**Deliverables**
- `scripts/ablation_phase4.py`: iterates all 18 experiments, records
  each as a `TrialRecord`, computes Delta Sharpe (paired) vs M0 monthly
  and vs `momentum_12_1` benchmark.
- Full report table with:
  * Sharpe + 95% CI per experiment
  * Delta Sharpe vs M0 with CI
  * Delta Sharpe vs `momentum_12_1` with CI
  * Mean daily turnover
  * Max drawdown
  * Placebo test on the OVERALL winner (n_iters = 200, per Review §4)

**Acceptance**
- 18 TrialRecords logged.
- Table populated.
- At least one method has `Delta Sharpe > 0` vs `momentum_12_1` with
  95% CI excluding zero (if this fails, phase 4 conclusion is that
  portfolio construction alone cannot close the gap on this window —
  a legitimate result, not a failure).

## 4.F — Long-short exploration

Bonus experiment: winner of 4.E + short bottom-decile. Following
ROADMAP: only if long-only showed edge.

**Deliverables**
- `scripts/long_short_phase4.py`: replicates the winner of 4.E but
  with dollar-neutral or 130/30 long-short. Accounts for:
  * Borrow fee assumption (documented, default 15 bps annualised on
    short book — Trading 212 is long-only so this is analytical only)
  * Short-side transaction cost = long side (approximation)
- Report Sharpe + CI, Delta vs long-only winner.

**Acceptance**
- Script runs.
- Doc explicitly states whether long-short adds value or whether the
  extra complexity is not justified on this universe.

## 4.G — Phase 4 close-out

**Deliverables**
- `docs/phase4_results.md`: research-grade write-up with:
  * Scoreboard (per Review §10)
  * Full ablation table
  * IC → Sharpe attribution result
  * Explicit answers to:
    1. Where does the current setup lose IC → Sharpe efficiency?
    2. Which sizing method beats M0 with 95% CI?
    3. Which single constraint helps most / hurts most?
    4. Does any configuration produce `Delta Sharpe > 0` vs
       `momentum_12_1` with CI excluding zero?
    5. Does long-short add value on this universe?
  * Recommendation for Phase 5 (probabilistic model) with sizing
    lessons carried forward, or reconsideration if Phase 4 fails.

**Acceptance**
- Doc exists and answers each of the five questions.
- Locked-test audit log still empty of read events.
- `logs/trials.jsonl` extended by ≥ 18 Phase 4 records.

## Exit criteria for Phase 4

Phase 4 is done when:

1. All of 4.0–4.G are merged.
2. `uv run pytest` is green.
3. `configs/universe.csv` unchanged from Phase 1.
4. `logs/split_audit.jsonl` has zero `locked_test_read` events.
5. `logs/trials.jsonl` has ≥ 18 Phase 4 trial records.
6. `docs/phase4_results.md` explicitly addresses the five questions,
   presents the scoreboard, and either
   - declares a portfolio construction method that beats
     `momentum_12_1` on Delta Sharpe with 95% CI excluding zero, OR
   - explicitly concludes that portfolio construction alone cannot
     close the gap on this signal and motivates Phase 5's
     probabilistic-model direction.

Only after that does Phase 5 begin.

## Deferred to Phase 5+ or later

- **Probabilistic / distributional predictions** — Phase 5 quantile
  boosting produces `p(R > R_m)` and `E[R|X]`, enabling principled
  Kelly-fraction and CVaR-aware sizing that Phase 4's point-prediction
  optimizer cannot.
- **Real covariance estimator** — Phase 4 uses `Σ w_i · σ_i^2` for
  portfolio vol (ignoring cross-name correlations). A full covariance
  estimate (shrinkage, factor model, Ledoit-Wolf) would tighten the
  vol constraint but is deferred.
- **Meta-labeling** — Phase 5.1.
- **Rebalance-timing optimization** (adaptive rebalance frequency,
  turnover-cost-aware timing) — Phase 5.2 or later.
- **Sector-neutral construction** (portfolio strictly neutral vs
  sector exposures, not just capped) — extend if Phase 4 shows sector
  concentration is a persistent problem.
