# Review of the Investment-Model Roadmap

## Overall assessment

The proposed direction is substantially stronger than the original
setup:

> 12 tickers → direction classifier → buy/sell

The strongest ideas are:

-   cross-sectional ranking;
-   a much larger investable universe;
-   classical factor features;
-   probabilistic forecasts;
-   an explicit portfolio/risk layer.

The main weakness is not the choice of ML model. It is **data integrity
and validation design**. A sophisticated model built on
survivorship-biased, non-point-in-time, repeatedly inspected test data
will produce a convincing but unreliable backtest.

------------------------------------------------------------------------

## 1. Cross-sectional ranking --- make this the core

This should be the central change in framing.

Instead of:

> Will AAPL go up over the next 10 days?

ask:

> Which stocks are likely to outperform the rest of the investable
> universe over the next 10 days?

A suitable target is:

\[ y\_{i,t} = R\_{i,t`\rightarrow `{=tex}t+h} -
R\_{benchmark,t`\rightarrow `{=tex}t+h} \]

or the cross-sectional rank of this excess return.

This directly trains the model for the eventual stock-selection problem.

### Important correction

The claim:

> A weak per-ticker signal such as 52% accuracy becomes statistically
> meaningful when averaged across many bets.

is too strong.

Breadth helps only when residual errors are sufficiently independent. If
the model makes the same systematic error across 500 correlated stocks,
increasing the number of positions does not remove that error.

For this reason, classification accuracy should not be a primary metric.

Better metrics include:

-   rank IC / Spearman correlation;
-   top-decile minus universe return;
-   excess return;
-   turnover-adjusted performance;
-   Sharpe/Sortino;
-   drawdown;
-   calibration for probabilistic models.

------------------------------------------------------------------------

## 2. Universe extension --- necessary, but beware survivorship bias

Twelve mega-cap stocks are too few for a meaningful cross-sectional
strategy.

A universe of roughly 500--1,000 liquid US equities is much more
appropriate.

However, using today's S&P 500 constituents and downloading their
historical prices creates **survivorship bias**.

The correct universe is point-in-time:

\[ U_t =
{`\text{securities that were actually investable at time }`{=tex}t} \]

This means historical additions, removals, delistings, mergers and
bankruptcies matter.

Otherwise the model is implicitly given future information: it knows
which companies survived until today.

This should be treated as a first-class data-engineering problem.

------------------------------------------------------------------------

## 3. Classical factors --- useful, but fundamentals must be point-in-time

The proposed factors are sensible:

-   momentum;
-   quality;
-   value;
-   volatility;
-   leverage;
-   profitability.

Price-derived factors are relatively straightforward.

Fundamental data are more dangerous.

If a company reports Q1 earnings on May 15, those numbers cannot appear
in a feature vector dated March 31.

The relevant timestamp is not merely:

\[ fiscal_period \]

but:

\[ information_available_date \]

Therefore fundamental features require filing/publication dates and
appropriate reporting lags.

A practical sequence would be:

1.  build the first cross-sectional model using price/volume-derived
    features;
2.  validate that it contains genuine OOS signal;
3.  add point-in-time fundamentals afterward.

A short free fundamental history is also problematic because it covers
too few market regimes.

------------------------------------------------------------------------

## 4. Options features --- postpone

This is currently ranked too highly.

`yfinance` can expose current option chains, but training a historical
ML model requires historical option surfaces:

\[ IV\_{i,t}(K,T) \]

over many years.

Useful derivatives features would include:

-   implied minus realized volatility;
-   IV skew;
-   term structure;
-   option-implied tail risk;
-   potentially put/call measures.

Without historical options data, these cannot be reconstructed honestly.

Good historical options data are generally not a free retail-tier
dataset.

**Recommendation:** move options far down the roadmap until the core
equity model demonstrates OOS value.

------------------------------------------------------------------------

## 5. Low-vol / low-beta --- use primarily as risk control

The roadmap currently says approximately:

> Expected absolute return near market with \~30% lower volatility.

That should not be treated as an expectation.

Historical low-volatility and low-beta anomalies are real research
topics, but their performance varies across regimes and is sensitive to
portfolio construction, factor exposures, transaction costs and
implementation choices.

Rather than treating low volatility as a guaranteed alpha source, use:

\[ `\sigma`{=tex}\_i,`\quad `{=tex}`\beta`{=tex}\_i,`\quad `{=tex}IVOL_i
\]

as model features and portfolio constraints.

For example:

\[ `\sigma`{=tex}*P `\leq `{=tex}`\sigma`{=tex}*{max} \]

or constrain beta, concentration and factor exposures.

This fits the broader objective better: **risk management rather than
reliance on a single anomaly**.

------------------------------------------------------------------------

## 6. Probabilistic forecasting --- integrate it with cross-sectional ranking

This is one of the strongest directions, but it should not necessarily
be a separate late-stage feature.

Instead of predicting raw returns, model the distribution of excess
returns:

\[ p(R\_{i,t+h}-R\_{benchmark,t+h}`\mid `{=tex}X\_{i,t}) \]

From this distribution, calculate:

\[ E\[R_i-R_m\] \]

\[ P(R_i\>R_m) \]

\[ P(R_i\<0) \]

\[ Q\_{5%} \]

\[ VaR \]

\[ CVaR \]

This unifies stock ranking and risk estimation.

### Number of quantiles

Five quantiles:

\[ 0.10, 0.25, 0.50, 0.75, 0.90 \]

are too sparse if the objective includes reconstructing a useful PDF and
estimating tail risk.

A better grid would include tails, for example:

\[
0.01, 0.025, 0.05, 0.10, 0.20,`\ldots`{=tex},0.80, 0.90, 0.95, 0.975, 0.99
\]

A first implementation could use quantile LightGBM/XGBoost and monotonic
interpolation.

### Kelly sizing

Do not make Kelly sizing a core early component.

Kelly is extremely sensitive to estimation error in expected
returns---the quantity that is particularly difficult to estimate in
financial markets.

If eventually used, fractional Kelly such as 0.1--0.25 Kelly is
substantially more defensible than full Kelly.

------------------------------------------------------------------------

## 7. Multi-timeframe features --- cheap, but likely incremental

Weekly/monthly versions of existing indicators are inexpensive to
implement.

However, features such as:

-   SMA 20/50/200;
-   EMA;
-   weekly momentum;
-   monthly momentum;
-   rolling volatility;

will be strongly correlated.

XGBoost can tolerate this, but these features do not create much new
independent information.

For a cross-sectional strategy, relative transformations may be more
valuable:

\[ rank(momentum\_{i,t}) \]

\[ zscore(volatility\_{i,t}`\mid `{=tex}sector) \]

\[ rank(valuation\_{i,t}`\mid `{=tex}sector) \]

The relative position of a stock within the market or sector can be more
informative than its absolute indicator value.

------------------------------------------------------------------------

## 8. Cross-asset and regime context --- keep

This is a useful direction.

Potential market-level features include:

-   VIX level and percentile;
-   VIX term structure;
-   10Y, 2Y and 3M Treasury yields;
-   10Y--2Y and other yield-curve measures;
-   high-yield credit spreads / OAS;
-   SPX realized volatility;
-   market breadth;
-   market momentum;
-   DXY;
-   liquidity/stress indicators.

One correction: `HYG / TLT` is not literally a credit spread. A proper
high-yield OAS series is preferable when available.

These variables are best interpreted primarily as **market
regime/context features**, not direct stock-specific predictors.

------------------------------------------------------------------------

# Missing priority #0: build an honest research framework

This should come before every modelling improvement.

The current baseline reports a:

> best config on forward test 2026-04-24 → 2026-09-12

If that period has been inspected repeatedly and configuration choices
were made based on its performance, it is no longer a true test set.

It has effectively become validation data.

That is not fatal, but it must be treated honestly.

A better process is:

\[ Train `\rightarrow`{=tex} Validation `\rightarrow`{=tex}
WalkForward OOS `\rightarrow`{=tex} Locked Test `\rightarrow`{=tex} Live
\]

The locked test should remain untouched until:

-   features;
-   targets;
-   model family;
-   hyperparameters;
-   portfolio rules;
-   transaction-cost assumptions;

have been selected.

The portfolio simulation also needs to account for:

-   point-in-time universe membership;
-   delistings;
-   corporate actions;
-   publication/reporting lags;
-   transaction costs;
-   slippage;
-   turnover;
-   liquidity;
-   realistic rebalance timing.

Without this foundation, additional modelling complexity is secondary.

------------------------------------------------------------------------

# Sharpe targets should be removed

Statements such as:

> Cross-sectional ranking + factors should achieve Sharpe 0.8--1.2.

are not justified ex ante.

There is no reliable reason to assume that range before running a
rigorous OOS experiment.

Similarly:

> Beyond Sharpe 1.2 requires alternative data or intraday data.

is not a defensible boundary.

Alternative data do not guarantee high Sharpe, and traditional data do
not impose a fixed Sharpe ceiling.

A better principle is:

> **The achievable OOS Sharpe is unknown until measured.**

A robust Sharpe of 0.7 with low drawdowns and useful diversification
relative to SPY could already be valuable.

Conversely, if a retail-data backtest suddenly produces:

\[ Sharpe = 1.5+ \]

the first reaction should be to search for:

-   leakage;
-   survivorship bias;
-   unrealistic costs;
-   selection bias;
-   repeated test-set optimization.

------------------------------------------------------------------------

# Recommended roadmap

## Phase 0 --- Research infrastructure

Build:

-   point-in-time datasets;
-   reproducible feature generation;
-   walk-forward validation;
-   transaction-cost model;
-   leakage tests;
-   benchmark suite.

Benchmarks should include at least:

-   SPY;
-   equal-weight universe;
-   simple momentum;
-   low-volatility;
-   simple factor portfolio.

------------------------------------------------------------------------

## Phase 1 --- Larger universe

Move from 12 securities to roughly 500--1,000 liquid US equities.

Use a point-in-time investable universe rather than today's surviving
constituents.

------------------------------------------------------------------------

## Phase 2 --- Cross-sectional baseline

Start with price/volume-derived features.

Target:

\[ R\_{i,t+h}-R\_{benchmark,t+h} \]

or its cross-sectional rank.

Use a simple model first:

-   linear/ridge baseline;
-   LightGBM/XGBoost ranking/regression.

Do not add sophisticated probabilistic architecture until this stage
demonstrates OOS signal.

------------------------------------------------------------------------

## Phase 3 --- Factor features

Add:

-   momentum;
-   volatility;
-   beta;
-   idiosyncratic volatility;
-   eventually value;
-   profitability;
-   quality;
-   leverage.

Fundamental variables must be point-in-time.

------------------------------------------------------------------------

## Phase 4 --- Portfolio and risk layer

Convert rankings into an actual portfolio.

Control:

-   position concentration;
-   sector concentration;
-   beta;
-   volatility;
-   factor exposures;
-   turnover;
-   liquidity.

Initially prefer long-only.

A simple first strategy could be:

\[ `\boxed{\text{Long top 10–20\% + cash/benchmark}}`{=tex} \]

Shorting the bottom decile should come later because it introduces:

-   borrow availability;
-   borrow fees;
-   short squeezes;
-   asymmetric transaction costs;
-   additional operational complexity.

------------------------------------------------------------------------

## Phase 5 --- Probabilistic cross-sectional model

Estimate:

\[ p(R_i-R_m`\mid `{=tex}X) \]

rather than only a point prediction.

Use quantile boosting as the first baseline.

Evaluate with:

-   pinball loss;
-   CRPS;
-   calibration;
-   tail calibration;
-   portfolio-level realized performance.

------------------------------------------------------------------------

## Phase 6 --- Ensemble

Only after multiple individual models demonstrate independent OOS value.

Start with:

\[ p\_{ensemble}(r)=`\frac{1}{N}`{=tex}`\sum`{=tex}\_i p_i(r) \]

Then test optimized static weights:

\[ p\_{ensemble}(r)=`\sum`{=tex}\_i w_i p_i(r) \]

Only afterward consider:

-   rolling weights;
-   regime-dependent weights;
-   dynamic meta-models.

The relevant question is not whether model architectures differ, but
whether their **OOS errors differ**.

------------------------------------------------------------------------

## Phase 7 --- Regime/context modelling

Add market-level context such as:

-   volatility regime;
-   rates;
-   credit stress;
-   market breadth;
-   market momentum;
-   dollar/liquidity conditions.

HMM or explicit regime classifiers can be tested here if simpler regime
features prove useful.

------------------------------------------------------------------------

## Phase 8 --- Advanced distribution models

Only if quantile boosting and simple ensembles demonstrate value:

-   HMM;
-   Student-t GARCH;
-   Mixture Density Networks;
-   distributional boosting;
-   potentially normalizing flows;
-   dynamic mixture-of-experts/meta-model.

Complexity should have to earn its place through OOS improvement.

------------------------------------------------------------------------

## Phase 9 --- Historical options data

Add derivatives information only after acquiring a reliable historical
dataset.

Potential features:

\[ IV-RV \]

\[ IV skew \]

\[ term structure \]

\[ option implied tail risk \]

This is potentially valuable but is not an early high-ROI feature with
free retail data.

------------------------------------------------------------------------

# Proposed final objective

Do not frame the system as:

\[ `\max `{=tex}ExpectedReturn \]

A more defensible objective is:

\[ `\boxed{
\max ExpectedExcessReturn
\quad
\text{subject to explicit risk constraints}
}`{=tex} \]

For example:

\[ `\max`{=tex}\_w E\[R_P-R_m\] \]

subject to constraints on:

\[
`\sigma`{=tex}\_P,`\quad `{=tex}`\beta`{=tex}\_P,`\quad `{=tex}CVaR_P,`\quad `{=tex}turnover,`\quad `{=tex}concentration
\]

and sector/factor exposures.

The project then becomes less of a generic **"XGBoost predicts stocks"**
system and more of a **probabilistic cross-sectional
portfolio-allocation and risk-management system**.

That is a substantially stronger research objective.
