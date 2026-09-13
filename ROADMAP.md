# Roadmap: from daily direction classifier to probabilistic cross-sectional portfolio

Snapshot of directions worth exploring beyond the current daily-XGB direction-classifier setup.

Incorporates review feedback (2026-09) on data hygiene, validation design, and honest ex-ante claims.
The framing shift is from **"predict single-ticker direction"** to **"probabilistic cross-sectional portfolio-allocation and risk-management system"**.

## Current baseline (2026-09)

- Universe: 12 mega-cap tech tickers + BTC-USD.
- Features: technical indicators on daily OHLCV (returns, SMA/EMA trends, volatility, Bollinger, macro SPX/NDX).
- Model: XGBClassifier, 3-class direction (down / flat / up) on `target_period`-day forward return.
- Strategy: single-asset entry at `score >= ml_pred_score_threshold`, trailing exit at `score <= 0` after `target_period` cooldown.
- Latest forward test (2026-04-24 → 2026-09-12): strategy +6.75%, market_hold_active +8.30%, naive equal-weight +9.67%. Effective beta ~0.60, alpha ~+0.34%.

Structural limit of this approach appears to be around 6-7% while market does ~10% over the observed period.
Further tuning of `class_threshold` / `tail_quant` / thresholds is overfitting to the observed period, not improving signal.
Also: this "forward test" has been inspected repeatedly and used to pick configurations — it is de-facto validation data now, not an untouched test set.

---

## Phase 0 — honest research framework (must come first)

Without this foundation, additional modelling complexity is secondary — a sophisticated model built on survivorship-biased, non-point-in-time, repeatedly inspected test data will produce a convincing but unreliable backtest.

### 0.1 Splits and validation

- Explicit split hierarchy: `Train → Validation → Walk-forward OOS → Locked Test → Live`.
- **Locked test remains untouched** until features, targets, model family, hyperparameters, portfolio rules, and transaction-cost assumptions are all frozen.
- Walk-forward CV with expanding or rolling windows for hyperparameter selection.
- Every time a config is tuned by inspecting a period, that period must be re-labeled from "test" to "validation" in the log.

### 0.1a Purged / embargoed cross-validation

Standard "split by date" walk-forward is insufficient for financial data because target windows overlap. A 20-day forward return at time `t` overlaps with the 20-day forward return at `t+1`, `t+2`, …, `t+19` — so labels near the train/valid boundary are serially correlated and leak information.

Required (López de Prado, *Advances in Financial ML*, Ch. 7):

- **Purge:** remove training observations whose target window overlaps the validation set.
- **Embargo:** additionally drop a buffer of `k` observations immediately after the validation window on the train side, where `k ≥ h` (forward horizon).

Without this, walk-forward IC looks better than reality.

### 0.2 Point-in-time (PIT) data

- Universe membership PIT — the set of investable tickers at time `t` must reflect what was actually investable at time `t`, not today's survivors.
  - Free best-effort sources: Wikipedia history of S&P 500 changes, Kaggle datasets of delistings, CRSP if available. Not perfect PIT, but far better than today's constituents projected back.
- Fundamental features PIT — the relevant timestamp is `information_available_date` (filing date + reporting lag), not `fiscal_period_end`. SEC EDGAR gives filing timestamps.
- Corporate actions — splits, dividends, spin-offs, mergers must be adjusted consistently across the price series.

### 0.3 Realistic simulation

- Transaction costs (spread + commission + market impact).
- Slippage assumption for liquidity-weighted trades.
- Realistic rebalance timing (T+1 execution at open/close, not "same-day at close using close-as-signal").
- Turnover and capacity constraints.
- Optional: borrow fees and availability if shorting is added later.

### 0.4 Metric suite

For a cross-sectional ranking system, classification accuracy is not the primary metric. Use:

- **Rank IC** / Spearman correlation between predicted score and realized excess return.
- **Top-decile minus bottom-decile** return (or top-decile minus universe).
- **Turnover-adjusted performance** (net of transaction costs).
- **Sharpe / Sortino / Calmar.**
- **Max drawdown and time-to-recovery.**
- **Calibration** (for probabilistic models — coverage of prediction intervals, CRPS).
- **Deflated Sharpe Ratio** (López de Prado): when N configurations / hyperparameter combinations are tried, the Sharpe of the selected config is upward-biased. DSR discounts for the number of trials and the higher moments of returns. Any reported Sharpe from selected configs must be deflated — otherwise multiple-testing inflation masks itself as skill.

### 0.5 Benchmark suite

Every experiment reported vs a fixed set:

- SPY.
- Equal-weight of the universe.
- Simple 12-1 month momentum long-only top decile.
- Simple low-vol long-only bottom quintile.
- Naive multi-factor blend (equal-weight of the above).

### 0.6 Leakage sanity checks

Guard against unintentional information leakage with mechanical tests, run as part of every pipeline change:

- **Random-noise feature test:** inject a column of pure Gaussian noise into features. If it lands in the top-K by importance, something is wrong (either overfit or leaky training loop).
- **Shuffled-target test:** shuffle `y` across the training set and confirm model performance collapses to null. If it doesn't, there is leakage from features to target.
- **Feature-lookback audit:** for every feature, assert that computation at time `t` uses only data with timestamp `≤ t`. Automate this as a unit test.
- **Correlation of "future" columns:** any feature engineered from `t+1` or later data must be flagged and removed before training.

---

## Phase 1 — universe extension

- From 12 to roughly 500-1,000 liquid US equities.
- Point-in-time investable universe (Phase 0.2 must exist before this).
- Liquidity filter — minimum dollar volume, minimum price, exclude penny stocks.
- Storage plan — features cache scales ~500× current, plan bulk download + incremental update via yfinance.

## Phase 2 — cross-sectional baseline

Change of framing from time-series to cross-section.

- **Target:** `y_{i,t} = R_{i,t→t+h} − R_{benchmark,t→t+h}` or its cross-sectional rank.
- **Predictor input:** price/volume-derived features only in this phase (no fundamentals, no options).
- **Model:** start with ridge/lasso baseline, then LightGBM/XGBoost (regression or ranking loss).
- **Portfolio:** long top decile equal-weight. No shorting yet.
- **Goal:** demonstrate genuine OOS rank IC and positive top-decile alpha vs SPY, net of costs.

### Caveat on breadth

The claim that "even 52% accuracy becomes edge across 500 stocks" is only true when residual errors are sufficiently independent across names. If the model makes the same systematic error on correlated tickers (e.g. all tech during a sector selloff), breadth does not diversify it away. Measure IC, not accuracy, and inspect residual correlation.

### 2.1 Signal decay analysis (diagnostic)

Before locking `target_period` and rebalance frequency, measure IC as a function of horizon on a validation split:

`IC(h) = corr(score_t, R_{t → t+h})  for h ∈ {1, 5, 10, 20, 40, 60, 120}`

- The `h` at which IC peaks is the natural target horizon.
- The `h` at which IC decays to zero bounds the useful holding period.
- IC persistence across many `h` values indicates a slow signal (low turnover, monthly rebalance).
- IC concentrated at short `h` indicates a fast signal (high turnover, weekly rebalance and higher transaction cost sensitivity).

Cheap experiment, must precede choosing `target_period` for the production model.

### 2.2 Multi-horizon consensus (optional)

Train the same architecture on 5-, 20-, and 60-day targets in parallel. At prediction time, combine into a consensus score:

- Simple: only take positions when all three horizons agree in direction.
- Weighted: average score weighted by each horizon's OOS IC.

More robust than a single horizon because it filters out short-lived noise. Adds complexity — treat as optional enhancement after the single-horizon Phase 2 baseline is working.

## Phase 3 — factor features

Add classic factor signals (proven across decades of research):

- **Momentum:** 12-1 month excess return.
- **Volatility:** rolling σ, idiosyncratic vol.
- **Beta:** rolling regression on market.
- **Quality:** ROE, earnings stability, low leverage (requires fundamentals — Phase 3.5).
- **Value:** P/E, P/B, EV/EBITDA (requires fundamentals — Phase 3.5).
- **Profitability:** gross profitability, ROA.

### Cross-sectional / relative transformations

For a cross-sectional model, relative values usually contain more signal than absolute values:

- `rank(momentum_i,t)` within the universe.
- `zscore(vol_i,t | sector)`.
- `rank(valuation_i,t | sector)`.

Sector-neutral or market-neutral transformations remove common factor exposure and leave the cross-sectional signal.

### Fractional differentiation of price features

Standard practice — use `log_return` — kills long-memory in the series (stationary but memoryless). Using `log_price` directly is non-stationary. Fractional differentiation with `d ∈ (0, 1)` (López de Prado, Ch. 5) is the compromise:

- `d = 1` → standard first difference (stationary, no memory).
- `d = 0` → raw log price (non-stationary, full memory).
- `d ≈ 0.3–0.6` → typically enough to make the series pass ADF stationarity test while preserving useful long-memory.

Per-ticker `d` can be tuned as the minimum value at which ADF rejects unit root. Cheap to implement, potentially adds slow-trend signal that XGB otherwise cannot see from stationary returns alone.

### 3.5 Fundamentals (only when PIT infrastructure exists)

Fundamentals require strict PIT handling — Q1 numbers reported May 15 cannot appear in a March 31 feature vector.

Data sources:
- **SEC EDGAR** — raw filings with real filing timestamps. The correct source for PIT if engineered carefully.
- **SimFin free tier** — 5 years of history, convenient but insufficient regime coverage.
- **Yahoo Finance** `Ticker.financials` etc. — convenient but does not expose reliable filing dates.

Free fundamental history is often short and covers few regimes. Treat fundamentals as an enhancement to Phase 2, not a foundation.

---

## Phase 4 — portfolio and risk layer

Convert model rankings into an actual portfolio with explicit constraints.

- **Position sizing:** equal-weight or inverse-vol within the selected decile.
- **Constraints:**
  - Max single-name weight.
  - Sector concentration cap.
  - Portfolio beta / volatility / factor exposure limits.
  - Turnover limit.
  - Liquidity floor.
- **Rebalance frequency:** start monthly (lower turnover, lower transaction costs).
- **Objective:** `max E[R_P − R_m]` subject to `σ_P ≤ σ_max`, `|β_P − β_target| ≤ ε`, `CVaR_P ≤ CVaR_max`, `turnover ≤ T_max`.

### Long-only first

Long-only precedes long-short. Shorting introduces:

- Borrow availability constraints.
- Borrow fees.
- Short-squeeze risk.
- Asymmetric transaction costs.
- Additional operational complexity.

Only add shorting after long-only shows meaningful OOS alpha.

### Low-vol / low-β integration

Use vol and β as **features and as portfolio constraints**, not as a standalone alpha thesis:

- Features: `σ_i`, `β_i`, `IVOL_i` fed into the ranking model.
- Constraints: portfolio-level `σ_P` and `β_P` bounds.

Do not promise "30% less vol, higher Sharpe" ex ante. Historical low-vol premium is real (Frazzini-Pedersen "Betting Against Beta", 2014) but regime-dependent and sensitive to construction.

---

## Phase 5 — probabilistic cross-sectional model

Move from point prediction of excess return to its distribution:

`p(R_i − R_m | X_i, market_state)`

From this distribution derive:

- `E[R_i − R_m]` — expected excess return.
- `P(R_i > R_m)` — probability of outperformance.
- `P(R_i < 0)` — absolute downside probability.
- `Q_{5%}`, `VaR`, `CVaR` — tail risk measures for sizing.

This unifies stock ranking and risk estimation in one model.

### Quantile grid

Five quantiles (0.10, 0.25, 0.50, 0.75, 0.90) are too sparse for reconstructing a useful PDF and estimating tail risk.

Better grid, focused on tails:

`0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99`

Implement with quantile LightGBM/XGBoost + monotonic post-processing to prevent quantile crossing.

### Position sizing from distribution

- Simple: weight ∝ `E[R_i − R_m]` clipped to constraints from Phase 4.
- Better: fractional Kelly (0.1-0.25 Kelly, not full Kelly). Full Kelly is extremely sensitive to estimation error in expected returns, and expected returns are exactly the quantity that is hardest to estimate in financial markets.
- Best: full risk-aware optimizer using `CVaR` from the predicted distribution.

### Evaluation

- Pinball loss on each quantile.
- CRPS (Continuous Ranked Probability Score) as scalar summary.
- Calibration plots (empirical coverage of predicted intervals).
- Tail calibration (frequency of realized returns beyond Q_{5%}, Q_{95%}).
- Ultimately: portfolio-level realized Sharpe / drawdown after applying the distribution to sizing.

### Not Gaussian Processes

GPs were considered and rejected: O(N³) complexity is prohibitive on 500 × 3000 days, and Gaussian likelihood is a poor fit for fat-tailed skewed financial returns. Quantile boosting handles both cleanly.

### 5.1 Meta-labeling

Two-stage architecture (López de Prado, Ch. 3):

1. **Primary model** — decides direction: buy / no-buy for each cross-sectional signal. Can be simple (rule-based) or the quantile/ranking model above.
2. **Secondary (meta) model** — takes the primary model's signal *plus context features* (regime, volatility, recent primary-model accuracy) and predicts whether *this specific signal* should actually be traded, and at what size.

Benefits:
- Reduces false positives without retraining the primary model.
- Enables position sizing that is conditional on model confidence.
- Separates the "when to enter" decision from the "how much to bet" decision, which are structurally different problems.

Fits naturally between the ranking model (Phase 2-3) and the portfolio construction (Phase 4). The meta model can be a small XGB / logistic regression on the primary's output + regime features.

---

## Phase 6 — ensemble

Only after multiple individual models demonstrate independent OOS value.

Start simple:

`p_ensemble(r) = (1/N) Σ_i p_i(r)`

Then test optimized static weights:

`p_ensemble(r) = Σ_i w_i p_i(r)`

Only afterward consider rolling weights, regime-dependent weights, dynamic meta-models.

**Key criterion:** the relevant question is not whether model architectures differ, but whether their **OOS errors differ**. Two XGB models with different hyperparameters usually make correlated mistakes and gain nothing when averaged. A tree model plus a linear model plus a nearest-neighbour model — those may have genuinely different failure modes.

---

## Phase 7 — regime / context features

Market-level features enter as context (either as inputs to the cross-sectional model or as gating variables for portfolio exposure):

- VIX level and percentile.
- VIX term structure (spot vs 3M).
- Treasury yields: 3M, 2Y, 10Y.
- Yield curve slope (10Y − 2Y).
- **High-yield credit spreads / OAS** (not HYG/TLT — that's a duration-mixed proxy; use BAML HY OAS from FRED).
- SPX realized vol.
- Market breadth (% of stocks above 200-day MA).
- Market momentum (12-1 month SPX).
- DXY (dollar strength) for multinational names.
- Liquidity / stress indicators (TED spread, LIBOR-OIS if available).

Interpretation: these are **regime/context features**, not direct stock-specific predictors. They condition the cross-sectional model's expectations, not replace them.

HMM or explicit regime classifiers can be tested here if simpler regime features prove useful.

---

## Phase 8 — advanced distribution / architecture

Only if quantile boosting + simple ensembles demonstrate OOS value. Complexity must earn its place through measured OOS improvement.

Candidates:

- HMM for regime-conditional distributions.
- Student-t GARCH for volatility dynamics.
- Mixture Density Networks.
- Distributional gradient boosting (NGBoost).
- Normalizing flows.
- Dynamic mixture-of-experts / meta-model over multiple base models.

---

## Phase 9 — historical options data (late)

yfinance exposes **current** option chains but training an ML model requires **historical option surfaces** `IV_{i,t}(K, T)` over many years, which are not free retail-tier data.

Potential features when historical data is acquired:

- `IV − RV` (implied minus realized volatility).
- IV skew.
- Term structure.
- Option-implied tail risk.
- Put/call ratios.

Real predictive edge, especially around earnings, but the data acquisition problem must be solved first. OptionMetrics, CBOE DataShop, or equivalent are typical sources — not free.

---

## Explicitly not recommended

- **LSTM / Transformer on daily OHLCV** — will not beat XGB on this signal-to-noise, only more complex.
- **Reinforcement learning** on historical financial data — overfits to specific regimes, no evidence of out-of-sample robustness at retail level.
- **Reddit / Twitter sentiment** without proper infrastructure — noise dominates signal in ad-hoc scrapes.
- **Full Kelly sizing** — pathologically sensitive to estimation error in expected returns.

---

## Data sources (retail tier)

| Source | What | Cost | PIT-friendly? |
|---|---|---|---|
| yfinance | OHLCV, splits/dividends, current option chains | free | partial (survivorship risk) |
| SEC EDGAR | raw filings with filing dates | free | yes (if engineered) |
| SimFin | fundamentals, 5-year history | free tier | partial |
| FRED | macro (rates, spreads, indices) | free | yes |
| Wikipedia + Kaggle | S&P constituent history, delistings | free | best-effort |
| Polygon.io | tick data | limited free tier | yes |
| Alpaca | brokerage-tier data via API | free with account | yes |
| OptionMetrics / CBOE DataShop | historical option surfaces | paid | yes |

---

## On Sharpe expectations

Do not attach ex-ante Sharpe targets to phases. **The achievable OOS Sharpe is unknown until measured.**

Ballparks from published research on similar setups (US equity cross-section, daily data, retail-tier features) suggest Sharpe roughly in 0.5-1.0 range after realistic costs is plausible but not guaranteed. A robust OOS Sharpe of 0.7 with low drawdown and low correlation to SPY would already be a valuable result.

If a retail-data backtest suddenly produces Sharpe 1.5+, the first reaction should be to search for:

- Look-ahead leakage.
- Survivorship bias.
- Unrealistic transaction costs.
- Selection bias in features / hyperparameters.
- Repeated test-set optimization masquerading as OOS.

Alternative data / intraday do not guarantee higher Sharpe, and traditional data do not impose a Sharpe ceiling. Both statements from the original ROADMAP were overclaims.

---

## Final objective

Not this:

`max ExpectedReturn`

But this:

`max E[R_P − R_m]  subject to  σ_P ≤ σ_max,  |β_P − β_target| ≤ ε,  CVaR_P ≤ CVaR_max,  turnover ≤ T_max,  sector/factor exposure limits`

The project becomes not "XGBoost predicts stocks" but a **probabilistic cross-sectional portfolio-allocation and risk-management system**. That is a substantially stronger research target and matches the actual scale of achievable edge on retail-tier data.