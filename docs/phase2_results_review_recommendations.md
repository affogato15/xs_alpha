# Phase 2 Review --- Methodological Notes and Recommendations

## Overall assessment

**Phase 2: PASS.**

The result is credible and useful precisely because the model did not
produce implausibly strong performance. The main conclusion is not that
LightGBM has no predictive information, but that the current
price/volume feature set has not demonstrated **robust incremental value
over simple factor portfolios**.

Key evidence:

-   Ridge aggregate rank IC: **−0.0068**, 95% CI **\[−0.0231,
    +0.0107\]**
-   LightGBM aggregate rank IC: **+0.0105**, 95% CI **\[−0.0043,
    +0.0260\]**
-   LightGBM net Sharpe: **0.75**
-   SPY Sharpe: **0.74**
-   Equal-weight Sharpe: **0.90**
-   Momentum 12-1 Sharpe: **0.96**
-   Naive-blend Sharpe: **0.93**

The current evidence supports:

> A weak positive nonlinear price/volume signal may exist, but it is
> statistically thin and does not currently provide incremental economic
> value over simple factor benchmarks.

This is a legitimate research result and is sufficient to proceed to
Phase 3.

## 1. Correct the interpretation of the LightGBM IC confidence interval

The current write-up says that because LightGBM's CI is tilted higher
and its lower bound is close to zero, the underlying signal is not zero
but noisy. That conclusion is too strong.

The result is:

`IC_LGBM = 0.0105, 95% CI = [-0.0043, +0.0260]`.

Because the interval crosses zero, the data are compatible with both a
small positive signal and zero signal.

Recommended wording:

> The LightGBM result is compatible with a small positive signal, but
> also with zero signal. The current development sample is insufficient
> to establish a robust positive aggregate IC.

This distinction should be preserved throughout subsequent phases.

## 2. Positive strategy Sharpe is not evidence of alpha

The LightGBM portfolio has `Sharpe = 0.746` with 95% CI `[0.06, 1.41]`.
The lower bound narrowly exceeding zero is interesting, but testing
whether the strategy Sharpe is merely positive is too weak. A passive
equity portfolio already has positive expected return and historically
positive Sharpe.

The economically relevant hypothesis is whether ML improves on an
investable benchmark:

`H0: U(ML) <= U(benchmark)`

where `U` may be Sharpe, Calmar, expected utility, or another predefined
portfolio metric.

Current results are:

-   LightGBM: **0.75**
-   Equal weight: **0.90**
-   Momentum: **0.96**
-   Naive blend: **0.93**

So LightGBM currently fails the economically relevant benchmark test.

### Recommendation

Add paired/bootstrap confidence intervals for incremental performance:

`Delta Sharpe = Sharpe_ML - Sharpe_benchmark`

and similarly for return, Calmar and MDD. Benchmark-relative performance
should become one of the primary model acceptance gates.

## 3. Treat Deflated Sharpe cautiously until research trials are tracked

The reported LightGBM DSR of approximately **0.94** looks strong, but
`n_trials = 2` materially understates the effective amount of research
selection.

Research decisions already include target horizon, target definition,
momentum/reversal hypotheses, feature families, model family, portfolio
construction, hyperparameter defaults, and earlier smoke experiments.

Introduce a machine-readable research-trial registry:

``` text
trial_id
timestamp
phase
target
horizon
feature_set
model
hyperparameters
portfolio_rule
primary_metric
result
reason_for_next_trial
```

This creates an auditable record of researcher degrees of freedom and
makes later multiple-testing corrections more meaningful. Until such a
registry exists, DSR should be treated as a secondary diagnostic rather
than headline evidence.

## 4. Increase placebo iterations

The current LightGBM placebo test uses only `n_iters = 10`, producing
approximately the 90th percentile and `p ≈ 0.10`. This is appropriate as
a smoke test but too coarse for research conclusions.

Use at least **200 placebo iterations**, or preferably 500 if runtime is
acceptable. This does not need to block Phase 3, but the larger placebo
distribution should become standard before making strong claims about a
feature set or model.

## 5. Investigate the momentum inconsistency before incorporating it into Phase 3

The most interesting diagnostic result is:

`IC(momentum_12_1, h=20) = -0.015, t = -2.9`

while the momentum portfolio simultaneously produces:

`annual return = 20.9%, Sharpe = 0.96`.

These results are not necessarily contradictory because rank IC and
portfolio performance measure different objects.

Possible explanations include nonlinear payoff concentrated in extreme
ranks, alpha existing primarily in the top decile, daily IC versus
monthly rebalancing, differences in target/benchmark construction,
sector exposures, time aggregation effects, a small number of regimes
dominating P&L, or implementation differences.

### Required diagnostic

Compute forward excess return by momentum decile:

`E[R_excess(t+20) | momentum decile]`

for all ten deciles.

Also report observation count, mean and median forward excess return,
bootstrap confidence intervals, and results by major time subperiod.

If the decile curve is clearly negative while the long-top-decile
momentum benchmark remains strong, investigate implementation
differences before using momentum as a Phase 3 model feature.

## 6. Add factor attribution for the LightGBM portfolio

Before adding explicit factor features, determine what the existing
LightGBM portfolio is already implicitly loading on.

At minimum compare LightGBM returns and holdings with momentum, low
volatility, equal weight and SPY/market.

Useful diagnostics include return correlation and holdings overlap:

`Overlap@10% = |TopDecile_LGBM ∩ TopDecile_Momentum| / |TopDecile_LGBM|`

A high correlation or holdings overlap would suggest that LightGBM has
primarily learned a nonlinear approximation to an existing factor rather
than independent alpha.

Eventually a simple attribution model can be used:

`R_LGBM = alpha + beta_M*R_M + beta_MOM*R_MOM + beta_VOL*R_VOL + epsilon`

The purpose is to separate true incremental signal from repackaged
factor exposure.

## 7. Phase 3 should use controlled feature-family ablations

Do not immediately train one model containing momentum, beta, value,
quality, profitability and all existing price/volume features. If the
combined model improves, that design makes it difficult to determine
why.

Recommended experiment sequence:

1.  Price/volume baseline
2.  Price/volume + momentum
3.  Price/volume + volatility/beta
4.  Price/volume + value
5.  Price/volume + quality
6.  Price/volume + profitability
7.  Price/volume + all accepted factor families

For each experiment report IC, Delta IC, Sharpe, Delta Sharpe versus the
fixed benchmark, and turnover. Where practical, also report placebo
percentile, stability by subperiod, factor exposure, holdings overlap
and transaction-cost sensitivity.

This turns Phase 3 into a controlled attribution experiment rather than
another model-selection exercise.

## 8. Define incremental economic value as the main acceptance criterion

Phase 2 demonstrates why statistical predictability alone is
insufficient. A feature or model can have positive IC, statistically
interesting coefficients and positive standalone Sharpe while still
being economically useless if a simpler portfolio produces better
risk-adjusted performance.

Phase 3 acceptance should therefore emphasize:

`Delta U = U(model) - U(fixed benchmark)`

after transaction costs.

Candidate utility metrics include net Sharpe, Calmar, maximum drawdown,
downside/tail metrics and turnover-adjusted performance. The benchmark
set should remain frozen during the experiment to reduce researcher
degrees of freedom.

## 9. Do not interpret failure to beat naive factors as evidence that more complex ML is required

Failure in Phase 3 should not automatically trigger Transformers,
reinforcement learning, intraday data or broad model shopping.

A valid result may simply be:

> Simple factor portfolios are difficult to beat.

If factor-aware LightGBM cannot produce incremental OOS value, the next
question should instead be: **Which component of the investment process
can ML improve reliably?**

One promising alternative is:

`Factor signals -> ML risk/weighting layer -> Portfolio`

A simple factor blend may determine **what to own**, while ML estimates
volatility, downside probability, tail risk and correlation/regime risk
and determines **how much to own**.

This may ultimately be a more productive application of ML than direct
stock-return prediction.

## 10. Recommended Phase 2 scoreboard

  Component                                  Assessment
  ------------------------------------------ ----------------------------------
  Research infrastructure                    **PASS**
  PIT universe                               **PASS**
  Leakage protection                         **PASS**
  Linear price/volume alpha                  **FAIL**
  Nonlinear price/volume alpha               **WEAK / INCONCLUSIVE**
  LightGBM vs SPY                            **Approximately tied on Sharpe**
  LightGBM vs simple factor benchmarks       **FAIL**
  Evidence sufficient to continue research   **YES**
  Locked test                                **KEEP SEALED**

## Phase 3 recommendation

**Proceed to Phase 3. Do not change the overall roadmap and do not begin
broad model shopping.**

Before or during early Phase 3:

1.  Correct the interpretation of the LightGBM IC confidence interval.
2.  Add incremental benchmark tests such as Delta Sharpe.
3.  Increase placebo iterations to at least 200 for research-grade
    results.
4.  Introduce a research-trial registry.
5.  Diagnose the negative momentum IC versus strong momentum-portfolio
    performance.
6.  Measure existing LightGBM factor exposure and holdings overlap.
7.  Add factor families through controlled ablation experiments.
8.  Judge new models primarily by **incremental net OOS economic
    value**, not standalone statistical significance.

The central Phase 3 research question should be:

> **Do PIT factor and fundamental features provide incremental OOS
> information relative to fixed, simple, investable factor benchmarks?**

That is a materially stronger research question than asking whether a
nonlinear model can predict stocks from technical indicators alone.
