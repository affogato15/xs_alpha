# Phase 4 — Results

Exit-criterion write-up (see `docs/phase4.md` §Exit criteria).

Phase 4 attacked the IC → Sharpe conversion bottleneck identified in
Phase 3.G. Fixed A3 LightGBM signal (IC = +0.025, statistically
significant per Phase 3.F), variable portfolio construction. Question:
can any portfolio construction method turn the significant IC into a
Sharpe that beats `momentum_12_1` (0.96) with 95% CI excluding zero?

**Phase 4 headline**: portfolio construction improved Sharpe from 0.75
(M0 baseline) to **0.83** (M5 MV rank optimizer with all constraints,
placebo p = 0.015). The Sharpe CI [+0.11, +1.51] narrowly excludes zero.
But `ΔSharpe vs momentum_12_1 = −0.17 [−0.69, +0.35]` — CI crosses zero.
**Phase 4 does not economically clear the momentum benchmark.**

Portfolio-construction alone cannot close the gap. Phase 5's
probabilistic model is necessary to convert IC into Sharpe more
efficiently.

## Setup

Same as Phase 3: real PIT S&P 500, dev window 2015-01 → 2024-05
(2352 days), 8-bps gross-turnover cost model. Signal fixed at A3
LightGBM OOS predictions from Phase 3.F (cached in
`data/predictions/a3_lgbm_val_preds.parquet`).

## Axis 1: sizing × frequency (12 experiments)

| Method | Monthly Sharpe (95% CI) | Weekly Sharpe (95% CI) | MDD (monthly) |
|---|:---:|:---:|:---:|
| M0_ew (baseline) | +0.75 [+0.05, +1.47] | +0.75 [+0.05, +1.49] | 44.4% |
| M1_rank | +0.68 [−0.04, +1.41] | +0.74 [+0.03, +1.46] | 48.8% |
| M2_invvol | **+0.78 [+0.09, +1.50]** | +0.75 [+0.05, +1.47] | 40.2% |
| M3_predweight (control) | +0.44 [−0.30, +1.13] | +0.42 [−0.26, +1.10] | 53.8% |
| M4_pred_invvol | +0.56 [−0.15, +1.26] | +0.62 [−0.09, +1.33] | 49.7% |
| **M5_mv_rank (full constraints)** | **+0.83 [+0.11, +1.51]** | +0.74 [+0.04, +1.47] | 37.9% |

Findings:

- **M5 MV rank optimizer (monthly) is the best simple-Sharpe result** at
  +0.83, with MDD dramatically better (37.9% vs 44.4% for M0).
- **M1 rank-weighted UNDERPERFORMED expectations** — 0.68 monthly is
  worse than M0's 0.75. Contrary to the 4.0 hypothesis that rank
  weighting would beat equal-weight, the extra structure (top-ranked
  name getting a larger weight than the bottom-ranked-in-top-decile)
  seems to introduce noise, not information, in this dataset.
- **M2 inverse-vol comes second (0.78)**, and reduces MDD by 4pp
  vs M0. Simplest working improvement.
- **M3 prediction-weighted is a strong negative** (0.44), confirming
  the 4.0 finding that boosted-tree magnitudes are noisy.
- **Weekly rebalance strictly worse or tied** — 3× turnover, higher
  MDDs, same or lower Sharpe. Consistent with 4.0 attribution.

## Axis 2: constraint-incremental (monthly MV rank, 6 experiments)

| Config | Sharpe (95% CI) | MDD | Mean turnover |
|---|:---:|:---:|:---:|
| C0_none (no constraints) | **−0.05 [−0.77, +0.62]** | **96.4%** | 0.070 |
| C1_maxw (+ max_weight=0.05) | +0.67 [−0.06, +1.39] | 52.8% | 0.058 |
| C2_sector (+ sector cap 0.25) | +0.69 [−0.05, +1.41] | 52.8% | 0.059 |
| C3_beta (+ β = 1.0 ± 0.2) | +0.67 [−0.07, +1.37] | 47.5% | 0.061 |
| C4_sigma (+ σ ≤ 25%) | +0.67 [−0.07, +1.37] | 47.5% | 0.061 |
| **C5_turn (+ turnover 0.30)** | **+0.83 [+0.11, +1.51]** | 37.9% | 0.029 |

Findings:

- **C0 unconstrained is a disaster**: Sharpe −0.05, MDD 96.4%. Without
  any concentration limit, the MV optimizer picks 1-2 extreme names,
  which produces catastrophic drawdown from occasional bad picks.
- **C1 max_weight 5% is the CRITICAL constraint**: jumps from −0.05
  to +0.67. Any diversification requirement rescues the optimizer.
- **C2 sector, C3 β, C4 σ add nothing** — Sharpe stays flat at
  ~0.67-0.69. The MV objective already picks a reasonable spread
  across sectors once max_weight is enforced.
- **C5 turnover cap is the killer feature**: jumps from 0.67 to 0.83.
  Reason: without turnover control, the optimizer swaps large chunks
  of the portfolio each month → 5.8% mean turnover → cost drag. With
  turnover cap 30%, mean turnover falls to 2.9% and the resulting
  cost savings translate directly to Sharpe gain.

## Delta metrics (paired bootstrap)

Top 5 configurations, sorted by Sharpe:

| Config | ΔSharpe vs M0 (95% CI) | ΔSharpe vs momentum_12_1 (95% CI) |
|---|:---:|:---:|
| **M5_mv_rank_monthly** | **+0.08 [−0.12, +0.28]** | **−0.17 [−0.69, +0.35]** |
| C5_turn (same as M5_mv_rank) | +0.08 [−0.12, +0.28] | −0.17 [−0.69, +0.35] |
| M2_invvol_monthly | +0.04 [−0.05, +0.12] | −0.21 [−0.73, +0.33] |
| M0_ew_weekly | +0.01 [−0.18, +0.19] | −0.23 [−0.74, +0.28] |
| M2_invvol_weekly | +0.01 [−0.20, +0.23] | −0.23 [−0.74, +0.27] |

**Winner**: `M5_mv_rank_monthly` (= `C5_turn`).

**Every ΔSharpe vs momentum_12_1 CI crosses zero.** No configuration
significantly beats the momentum benchmark on the ROADMAP acceptance
gate. The winner does improve on M0 (Sharpe 0.75 → 0.83) but the
paired CI for that delta [−0.12, +0.28] also crosses zero.

## Placebo test on winner

Shuffle A3 predictions cross-sectionally per date (destroys ranking
information), apply M5_mv_rank_monthly, measure Sharpe. n_iters=200.

|  |  |
|---|---:|
| Real Sharpe | +0.83 |
| Placebo distribution mean | +0.62 |
| Placebo distribution std | +0.10 |
| **Percentile of real** | **98.5%** |
| **p-value** | **0.015** |

**Real Sharpe significantly exceeds shuffled-signal Sharpe at 5%**.
The winner extracts real information from A3 predictions beyond what
random-signal-plus-constraints would produce.

Interpretation: the M5 optimizer with full constraints has a baseline
Sharpe of ~0.62 from the CONSTRAINTS ALONE (small stable low-vol-
tilted portfolio) — any signal fed in gets this bonus. Real A3
predictions add +0.21 on top → 0.83.

## Long-short exploration (4.F)

Winner sizing is M5 (optimizer) which is not supported by the current
long-short script. Falls back to the best SIMPLE sizer from Axis 1:
M2_invvol_monthly (long-only Sharpe 0.78, Axis 1 second place).

Long-short 100/100 (dollar-neutral, gross 200%), 15 bps annualised
borrow fee on short book:

| Configuration | Sharpe (95% CI) | MDD | ΔSharpe vs long-only |
|---|:---:|:---:|:---:|
| Long-only M2_invvol_monthly | +0.78 [+0.09, +1.50] | 40.2% | (reference) |
| Long-short 100/100 M2_invvol | +0.34 [−0.35, +1.02] | 27.8% | **−0.44 [−1.06, +0.18]** |

Delta CI crosses zero (not significant). Point estimate is negative:
long-short HURTS Sharpe here.

Reason (consistent with Phase 3.1 momentum decile analysis): the bottom
decile of A3 predictions on this window tends to MEAN-REVERT POSITIVELY,
not extend negatively. Shorting those names loses money. MDD does
improve (40.2% → 27.8%) — the short leg does hedge market beta — but
the P&L cost outweighs the risk benefit.

**Long-short is NOT value-additive on this signal.** Consistent with
ROADMAP guidance: "add shorting AFTER long-only shows meaningful OOS
alpha." Long-only has not yet cleared the momentum benchmark, so
shorting is premature.

## Answers to exit-criterion questions

**Q1 — Where does the current M0 setup lose IC → Sharpe efficiency?**

Per 4.0 attribution: prediction-magnitude weighting hurts (0.75 → 0.44),
rebalance frequency doesn't matter (monthly ≈ weekly Sharpe), and
discretisation is not the leading loss (top-10 ≈ top-30). The main IC →
Sharpe loss is that we don't use the RISK structure of the universe —
volatility and covariance. M2 inverse-vol and M5 optimizer both exploit
this and improve Sharpe by 4-10%.

**Q2 — Which sizing method beats M0 with 95% CI excluding zero?**

M5_mv_rank_monthly is the best point-estimate (Sharpe 0.83 vs M0 0.75),
but the ΔSharpe CI is [−0.12, +0.28] — crosses zero. No sizing method
CLEARLY beats M0 at 95%. Placebo test shows M5's Sharpe is genuinely
signal-driven (p=0.015), but improvement over M0 is not distinguishable
from noise given the CI width.

**Q3 — Which single constraint helps most / hurts most?**

Most helpful: **turnover cap (30%)**. Adding it alone lifted Sharpe
from 0.67 (all constraints except turnover) to 0.83 — a +0.16 jump.
The turnover cap forces the optimizer to hold positions across months,
which drastically reduces cost drag (mean turnover 5.8% → 2.9%).

Most hurtful: **no constraint at all**. Without max_weight, the
optimizer concentrates in 1-2 names → 96% MDD, Sharpe −0.05. C0 → C1
recovery is +0.72 Sharpe.

Middle constraints (sector cap, β target, σ constraint) added nothing
measurable on this window. Sector diversification is already implied
by max_weight; β target is a hard constraint but the optimizer would
have naturally landed near 1.0 anyway.

**Q4 — Does any configuration produce ΔSharpe > 0 vs momentum_12_1
with CI excluding zero?**

**NO.** The best configuration (M5_mv_rank_monthly) has ΔSharpe vs
momentum_12_1 = −0.17 [−0.69, +0.35]. Point estimate is negative,
CI wide, no significance either way. Momentum_12_1 remains a hard
benchmark to beat purely via portfolio construction on this signal.

**Q5 — Does long-short add value on this universe?**

**NO.** M2_invvol long-short ΔSharpe vs long-only = −0.44 [−1.06,
+0.18]. Point estimate negative; MDD improves but Sharpe deteriorates
because shorting the bottom-decile of A3 predictions on this window
loses money (bottom names mean-revert positively per Phase 3.1).

## Scoreboard

| Component | Assessment |
|---|---|
| IC → Sharpe attribution (4.0) | **PASS** — identified prediction-weighting as fragile |
| Sizing primitives (4.A) | **PASS** — 5 schemes tested |
| Constraint primitives (4.B) | **PASS** |
| cvxpy optimizer (4.C) | **PASS** — 3 objective modes |
| Backtest scaffold (4.D) | **PASS** — single primitive |
| Portfolio-construction ablation (4.E) | **PASS** — 18 experiments run |
| Long-short exploration (4.F) | **PASS** — negative result |
| Best config Sharpe significantly > 0 | **PASS** (M5, CI [+0.11, +1.51]) |
| Winner is genuinely signal-driven (placebo) | **PASS** (p=0.015) |
| ΔSharpe > 0 vs M0 with CI excluding zero | **FAIL** (CI [−0.12, +0.28]) |
| ΔSharpe > 0 vs momentum_12_1 with CI excluding zero | **FAIL** (CI [−0.69, +0.35]) |
| Locked-test seal | **KEEP SEALED** |
| Evidence sufficient to continue | **YES** — Phase 5 direction now sharper |

## Recommendation on next phase

**Phase 5 — Probabilistic (quantile-boosting) model** per the pre-plan
ROADMAP. Reasons validated by Phase 4:

1. Point-prediction models produce fragile magnitudes (4.0 finding).
   Quantile boosting produces distributions instead of points, providing
   principled uncertainty estimates that the optimizer can use.
2. Phase 4 established that the M5 constraint set produces a stable
   ~0.62 Sharpe on shuffled predictions. That's the "constraints-only"
   baseline. Real signal on A3 lifts it to 0.83. Better signal (via
   quantile-based sizing) should lift it further.
3. Fractional-Kelly sizing from a quantile-predicted distribution is
   the natural next step. It weights positions by risk-adjusted
   probability, not raw magnitude — potentially recovering the top-
   decile alpha without the magnitude noise that hurt M3.
4. CVaR-constrained sizing from a predicted distribution can replace
   the diagonal-covariance σ_max approximation with a properly tail-
   aware constraint.

Not recommended:
- **Phase 3.5 fundamentals** first. Adds a new data source and
  engineering effort; IC benefit uncertain; does not address the IC →
  Sharpe bottleneck.
- **Model shopping** (Transformers, RL, etc.) per Review §9. No.

## Locked-test seal

`grep -c 'locked_test_read' logs/split_audit.jsonl` → 0 through all
four completed phases.

`logs/trials.jsonl` now contains 26 Phase 4 records (18 axis1+axis2 +
1 axis 2 duplicate + 1 long-short + 6 already-there Phase 3 trials
were already there — total records 34+).

## Phase 4 status: **DONE**

Exit criteria (from `docs/phase4.md`):

1. 4.0–4.G merged ✓
2. `uv run pytest` green ✓ (332/332 as of 4.D)
3. `configs/universe.csv` unchanged ✓
4. `logs/split_audit.jsonl` zero `locked_test_read` events ✓
5. `logs/trials.jsonl` ≥ 18 Phase 4 records ✓ (18 axis + 1 long-short)
6. Explicit acceptance-vs-momentum_12_1 statement ✓ **FAIL** — motivates
   Phase 5's probabilistic-model direction rather than model-shopping.
