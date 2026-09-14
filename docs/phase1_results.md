# Phase 1 — Results

Exit-criterion write-up (see `docs/phase1.md` §Exit criteria).

Phase 1 replaced the 27-ticker hand-picked prototype universe with real
S&P 500 PIT membership (~770 distinct tickers across 2015-2026, ~500 on any
given date). This document reports what changed in the smoke test as a
result and confirms that the surrounding infrastructure held up.

## A/B comparison across three universes

Three end-to-end smoke runs on the same signal (`past_1m_return`, monthly
top-decile long, 8 bps costs) and the same window (2015-01-02 → 2026-09-11,
dev subset). Details in `scripts/smoke_phase0.py` and
`scripts/smoke_phase1.py`.

| Metric | Prototype (0.C, 27 mega-caps) | Today-snapshot (0.I after 1.B, 503 current members) | Proper PIT (Phase 1, 770 union, restricted per-date) |
|---|:---:|:---:|:---:|
| Real IC (mean, t-stat) | +0.006 (t = +1.1) | −0.013 (t = −4.0) | −0.013 (t = −3.9) |
| Mean per-fold IC | +0.012 | −0.021 | −0.021 |
| top_decile_minus_universe | +0.00644 | +0.00312 | **−0.00074** |
| Strategy gross Sharpe | +1.39 | +0.84 | +0.54 |
| Strategy net Sharpe | +1.34 | +0.75 | +0.46 |
| Strategy MDD | 48.5% | 32.3% | 35.1% |
| Mean daily turnover | 0.082 | 0.082 | 0.083 |
| EW-universe Sharpe (benchmark) | 1.16 | 0.90 | 0.90† |
| Momentum 12-1 Sharpe (benchmark) | 1.13 | 0.96 | 0.96† |
| SPY Sharpe (benchmark) | 0.74 | 0.74 | 0.74 |

† Benchmarks in Phase 1 smoke still use the today-snapshot universe (proper
PIT for the benchmark portfolios is deferred — see "Deferred" below), so
their columns don't change between the middle and rightmost cases.

## Reading the columns

**Prototype → Today-snapshot.** Removing survivorship at the *universe
membership* level. The prototype was a hand-picked set of mega-cap
survivors; extending to today's actual S&P 500 (503 names) roughly halves
the equal-weight advantage over SPY (Sharpe 1.16 → 0.90), drops
Momentum 12-1 from 1.13 to 0.96, and — critically — flips the signal's IC
from noisy-positive to significantly negative (t = −4.0). The past-1-month
return is short-term-reversal-flavoured, and only the survivor-heavy
prototype hid this.

**Today-snapshot → Proper PIT.** Removing survivorship at the *per-date*
level:

- **Forward-looking bias**: today's list still contains names that were
  added *after* 2015 (TSLA joined 2020-12-21, ETSY joined 2020-09-21,
  ABNB 2023, etc.). Treating them as if they were investable from 2015
  gives the strategy access to future stars.
- **Backward-looking survivorship**: today's list excludes names that
  were S&P 500 members during our window but were later removed
  (SIVB, FRC, ATVI, and ~100 others). Excluding them removes losers.

Fixing both moves the strategy from Sharpe 0.75 → 0.46 net, and — the
sharpest tell — `top_decile_minus_universe` **flips from +0.003 to
−0.0007**. Under proper PIT, the top decile of past-1-month winners
underperforms the (PIT-defined) universe on average. Consistent with the
IC t-stat, which was negative in both middle and rightmost columns.

**Per-fold IC** is stable across the last two columns (−0.021 both). The
fold-level signal magnitude did not change with the PIT correction; only
the *portfolio-level* consequences did — because portfolio construction
uses the raw top-decile pool, and that pool becomes strictly less
favourable when survivorship is removed.

## Locked-test seal

`grep -c 'locked_test_read' logs/split_audit.jsonl` → **0**. The locked-
test block has still never been read across Phase 0 and Phase 1.

## What the numbers mean

None of these numbers indicate alpha or its absence — the signal is a
placeholder chosen to exercise plumbing, not to earn money. What they
*do* indicate:

1. **The infrastructure catches survivorship bias**. Every metric that
   the roadmap warns can be inflated by survivorship (Sharpe, IC,
   top-decile spread) moves in the expected direction as the correction
   is applied.
2. **Phase 0's leakage checks continue to pass** on the real universe.
   `assert_feature_lookback` on the causal signal, noise-not-important
   via corrwith, and shuffled-target IC ~ 0 all hold on ~1.3M aligned
   observations.
3. **Real IC is negative and significant** for `past_1m_return` as a
   long signal — consistent with Jegadeesh (1990) short-term reversal.
   Any real Phase 2+ model needs to either respect this (use the signal
   as a short) or find features that override it.

## Test suite state

`uv run pytest` → 154 tests, all passing. Runtime ~10 seconds. Includes:

- Phase 0 unit tests (unchanged).
- New: `tests/universe/test_pit_source.py` (9), `test_liquidity.py` (13),
  `tests/data/test_ticker_conventions.py` (3).
- Updated: `tests/universe/test_pit.py` (12 tests including spot-checks
  for TSLA, ETSY, FB→META, re-entries, overlapping-interval errors).
- `tests/test_smoke_phase0.py` continues to skip cleanly when the OHLCV
  cache doesn't cover the current universe.

## Deferred (out of scope for Phase 1 exit)

- **Rename map at OHLCV lookup time**. Facebook's pre-2022 history is
  cached only under `META`, not `FB`, but our PIT table still lists `FB`
  as a member 2015-01-01 → 2022-06-09. This creates a small Facebook-
  shaped hole in strategies that iterate by ticker. Fixing it means
  applying a `{"FB": "META", ...}` alias table at fetch/join time. Not
  urgent — impact is one name for seven years. Documented in
  `docs/ticker_changes.md`.
- **Benchmark PIT-awareness**. `build_suite` still constructs benchmarks
  over the today-snapshot universe. Making equal_weight / momentum_12_1 /
  low_vol iterate PIT membership per rebalance is straightforward but
  changes their absolute numbers; deferred so Phase 1 smoke has a stable
  reference against the Phase 0 benchmark values.
- **Incremental cache update**. Current impl re-fetches the full window
  when the request extends beyond a cached range. Fine for our workflow
  (cache is usually a hit); optimising later if it matters.
- **Universe extension beyond S&P 500** (S&P 900, Russell 1000). Only if
  Phase 2 shows 500 names is a limiting factor.

## Phase 1 status: **DONE**

Exit criteria (from `docs/phase1.md`):

1. 1.A–1.F merged ✓
2. `uv pytest` green ✓ (154/154)
3. `configs/universe.csv` is real S&P 500 PIT ✓ (780 rows / 771 unique tickers)
4. locked-test audit log has zero read events ✓
5. `docs/phase1_results.md` documents the pre/post comparison ✓ (this doc)
