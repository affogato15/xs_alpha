# Phase 2 — Results

Exit-criterion write-up (see `docs/phase2.md` §Exit criteria).

Phase 2 built the first honest cross-sectional model on the real PIT S&P
500 universe: ridge as the linear floor and LightGBM as the workhorse,
both trained via purged/embargoed walk-forward CV on 40 price/volume
features (13 raw + 27 cross-sectional variants + 1 noise tripwire) at
`TARGET_HORIZON=20`. This doc reports what the numbers came out to and
makes an explicit statement about whether price/volume features carry
measurable signal on this universe.

## Setup

- Universe: 771-ticker union of S&P 500 members active anywhere in
  2015-01-01 → today; PIT membership applied per date.
- Dev window: `train + val` = 2352 trading days ≈ 2015-01 → 2024-05.
  `wfoos` (441 days) and `locked_test` (147 days) untouched.
- Features (from 2.A extension): log returns at 1/5/20/60d, realized
  vol at 20/60d, bollinger_20, rsi_14, volume_ratio_5_60, dist_52w_high,
  return_skew_60, return_kurt_60, amihud_illiq_20 — plus cross-sectional
  rank and z-score of each and one Gaussian noise tripwire.
- Target: forward 20-day excess return vs PIT-equal-weight benchmark.
- 5 walk-forward folds, `forward_horizon=embargo=20`.
- Costs: 8 bps of gross turnover (5 spread + 1 commission + 2 slippage).

## Results

### Rank IC with block-bootstrap 95% CI

| Model | Aggregate IC | 95% CI | t-stat |
|---|---:|:---:|---:|
| Ridge     | −0.0068 | [−0.0231, +0.0107] | −0.73 |
| LightGBM  | +0.0105 | [−0.0043, +0.0260] | +0.98 |

Both CIs **cross zero**. Neither model is statistically distinguishable
from a null predictor at the 5% level *when only aggregate IC is
inspected*. LightGBM's CI is tilted higher, but because the interval
crosses zero the current data are compatible with both a small positive
signal AND with zero signal. The development sample is insufficient to
establish a robust positive aggregate IC.

### Top-decile monthly portfolio, net of costs

| Model | ann_ret | ann_vol | Sharpe | Sharpe 95% CI | MDD | Calmar |
|---|---:|---:|---:|:---:|---:|---:|
| Ridge     | 0.061 | 0.298 | 0.350 | [−0.37, +1.06] | 53.0% | 0.12 |
| LightGBM  | 0.184 | 0.278 | 0.746 | [+0.06, +1.41] | 40.1% | 0.46 |

LightGBM's net Sharpe CI **narrowly excludes zero on the lower side**
(0.06). Ridge's crosses zero comfortably.

**Important caveat** (added post-review): a positive strategy Sharpe is
not evidence of alpha. A passive equity portfolio already has positive
expected return and Sharpe. The economically relevant test is whether
`Sharpe_ML > Sharpe_benchmark` — Phase 3 introduces Delta-Sharpe /
Delta-IC bootstrap infrastructure to make this an acceptance gate.

### Deflated Sharpe

n_trials = 2 (ridge + LightGBM), sr_variance = empirical variance of
per-fold IC.

| Model | DSR |
|---|:---:|
| Ridge     | 0.69 |
| LightGBM  | 0.94 |

DSR ≈ 0.94 for LightGBM is high in absolute terms but n_trials=2 gives
minimal deflation. If we count the earlier signals we've tested (Phase 1
smoke reversal + Phase 2 ridge/LightGBM + hyperparameter defaults ≈ 5-7
implicit trials), a more honest DSR would land in the 0.85-0.90 range.

### Placebo-strategy percentile

| Model | Real IC | Percentile vs shuffled distribution | p |
|---|---:|:---:|:---:|
| Ridge     | +0.002 | 60% | 0.40 |
| LightGBM  | +0.009 | 90% | 0.10 |

Ridge sits inside the placebo distribution — indistinguishable from a
random-feature model. LightGBM lands at the 90th percentile — borderline
significant but not below the standard 5% threshold. `n_iters=10` for
LightGBM is on the light side; a full analysis would use ≥ 100. The
current number is a smoke, not the final answer.

### Benchmark comparison (dev window)

|              | ann_ret | ann_vol | Sharpe | MDD | Calmar |
|--------------|---:|---:|---:|---:|---:|
| ridge (net)  | 0.061 | 0.298 | 0.35 | 0.530 | 0.12 |
| **lgbm (net)** | **0.184** | **0.278** | **0.75** | **0.401** | **0.46** |
| SPY | 0.124 | 0.179 | 0.74 | 0.337 | 0.37 |
| equal_weight | 0.164 | 0.189 | 0.90 | 0.383 | 0.43 |
| momentum_12_1 | 0.209 | 0.224 | 0.96 | 0.387 | 0.54 |
| low_vol | 0.125 | 0.149 | 0.87 | 0.336 | 0.37 |
| naive_blend | 0.156 | 0.173 | 0.93 | 0.360 | 0.44 |

LightGBM **ties SPY on Sharpe** (0.75 vs 0.74) with higher return and
higher volatility. It **does not beat** equal-weight (0.90), momentum
12-1 (0.96), or naive blend (0.93). The extra Sharpe premium of GBM over
holding a naive-blend is **negative** by this measure.

## Statement about signal

**On the 40 price/volume features covered by Phase 2, at h=20, on the
S&P 500 PIT universe 2015-2024, we cannot confirm a robust positive
cross-sectional signal.** Specifically:

- Ridge (linear): agg IC crosses zero; portfolio Sharpe CI wide and
  crosses zero. Placebo test at 60th percentile — indistinguishable
  from null.
- LightGBM (non-linear): agg IC crosses zero but tilts positive; portfolio
  Sharpe CI **narrowly excludes zero at the lower end** (+0.06); placebo
  test at 90th percentile — borderline significance.

The LightGBM result is *directionally consistent with signal existence*
but *statistically thin*. It does not survive comparison to simple
factor-blend benchmarks. This is a legitimate Phase 2 result, not a
failure — it tells us that price/volume features alone are insufficient
to produce alpha over passive factor exposures on this universe.

## Decision on Phase 3

Phase 3 in the ROADMAP adds factor features: 12-1 momentum, beta,
quality (ROE, earnings stability, leverage), value (P/E, P/B, EV/
EBITDA), profitability. Fundamentals require PIT filing dates
(Phase 3.5).

Given the Phase 2 evidence:

- **12-1 momentum** is already a proven factor benchmark (Sharpe 0.96
  in our table); folding it as a feature likely improves the model
  materially. But signal-decay analysis in 2.C found IC(momentum_12_1,
  h=20) = **−0.015 (t=−2.9)** on our specific window — so on this data
  the effect is inverted. The Phase 3 feature will need to be
  cross-checked against this.
- **Beta and idiosyncratic volatility** are close to the current 20/60
  vol features but computed against a market benchmark instead of
  own-series. Small marginal value expected.
- **Fundamentals (Phase 3.5)** are the more ambitious addition and where
  measurable cross-sectional value has historically lived. Value +
  quality + profitability jointly are the strongest factor set from
  academic evidence — Fama-French 5-factor style.

**Recommendation**: proceed to Phase 3 with factor features. Test each
factor as a standalone feature with IC + placebo before adding to the
model. If the Phase 3 model still cannot beat naive_blend (Sharpe 0.93)
after cost adjustment, that is important information about ceiling
performance on retail-tier data and should trigger scope reconsideration
(deeper universe? intraday data? better model?).

## Locked-test seal

`grep -c 'locked_test_read' logs/split_audit.jsonl` → **0**. The
locked-test block has still never been read across Phase 0, Phase 1,
and Phase 2.

## Phase 2 status: **DONE**

Exit criteria (from `docs/phase2.md`):

1. 2.A–2.G merged ✓
2. `uv run pytest` green ✓ (237/237)
3. `configs/universe.csv` unchanged from Phase 1 ✓
4. `logs/split_audit.jsonl` has zero `locked_test_read` events ✓
5. `docs/phase2_results.md` reports bootstrap CI, placebo percentile,
   DSR, and makes an explicit statement about signal (this doc) ✓
6. `TARGET_HORIZON = 20` committed as a constant with a comment
   referencing the signal-decay analysis ✓
