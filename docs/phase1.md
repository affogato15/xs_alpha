# Phase 1 — Universe Extension and Real PIT Membership

Purpose: replace the 27-ticker hand-picked prototype universe (0.C) with
point-in-time S&P 500 membership over the same 2015→today window, and prove
that the surrounding infrastructure still holds up when the universe grows
~20× and starts including tickers that were removed, renamed, or delisted
during the sample.

The 27-ticker prototype was structurally a *survivor set*. Every metric
computed on it — including the 0.G benchmark suite — is upward-biased. Phase
1 fixes this. Numbers reported on the Phase 1 universe are the first ones
that carry any evidential weight.

Order below is build-order. Cross-references to ROADMAP §Phase 1 given per
task.

## Scope decisions (locked in)

- **Universe**: S&P 500 only. ~500 names at any point in time; ~600-700
  distinct tickers across the full history window.
- **History depth**: 2015-01-01 → today. Matches existing OHLCV cache. Wikipedia
  S&P 500 changes are well-structured from ~2003; 2015+ has ~110 changes.
- **Bulk fetch**: implement now, batched via `yf.download([list])`. Sequential
  fetch of 500 tickers is ~30 min first-time; batched drops to ~2 min.

Broader universes (S&P 900, Russell 1000) and longer history (2005+, 2003+)
are deferred until the S&P 500 pipeline works end-to-end.

---

## 1.A — Fetch and freeze S&P 500 PIT source

Download the maintained PIT membership CSV from `fja05680/sp500` on GitHub
and commit it as a frozen snapshot. This replaces the originally-planned
Wikipedia scrape because Wikipedia removed its historical "Selected
changes" table from the main S&P 500 page — only the current-constituents
list remains, which is insufficient for PIT reconstruction. The
`fja05680/sp500` project maintains a compiled ticker-level in/out table
since 1996 (using multiple sources including archived Wikipedia revisions
and press releases) and updates it every couple of months.

**Deliverables**
- `scripts/fetch_sp500_source.py`: one-off script that pulls
  `sp500_ticker_start_end.csv` from
  `raw.githubusercontent.com/fja05680/sp500/master/` and writes it verbatim
  to `configs/sp500_ticker_start_end.csv` with a header comment recording
  the snapshot date and source URL.
- Regeneration is manual (`uv run python scripts/fetch_sp500_source.py`)
  and produces a diff for review, not an automatic commit.

**Acceptance**
- `configs/sp500_ticker_start_end.csv` contains ~1200-1400 rows with
  columns `ticker, start_date, end_date` (schema of the source).
- Empty `end_date` values indicate the ticker is currently in the index.
- Header comment records fetch date + source URL.

---

## 1.B — PIT membership normalisation

Transform the raw source CSV into our `(ticker, in_date, out_date)` schema,
clip to the 2015-today window, and overwrite `configs/universe.csv`.

**Deliverables**
- `src/universe/pit_source.py`: function
  `normalise_sp500_source(raw: DataFrame, window_start: date, window_end:
  date) -> DataFrame`. Renames `start_date → in_date`, `end_date →
  out_date`, drops rows whose entire lifetime falls outside the window,
  clips edges (`in_date = max(in_date, window_start)`, `out_date =
  min(out_date, window_end)` but only for closed rows).
- `scripts/build_universe_csv.py`: one-off that reads
  `sp500_ticker_start_end.csv`, applies the normalisation, and writes
  `configs/universe.csv` with a header comment documenting the source and
  window.
- The existing prototype `configs/universe.csv` is overwritten. Schema is
  unchanged, so `src/universe/pit.py` requires no code changes.

**Acceptance**
- `get_universe(2024-06-01)` returns ~500 tickers.
- Spot-check: `get_universe(2020-11-30)` does **not** include TSLA (added
  2020-12-21); `get_universe(2021-01-15)` does.
- Spot-check: `get_universe(2019-01-01)` does not include ETSY (added
  2020-09-21).
- Unit tests on `normalise_sp500_source` cover: ticker never removed,
  ticker added mid-window, ticker removed mid-window, ticker fully outside
  the window (dropped), ticker with re-entry (two rows preserved).

**References:** ROADMAP §Phase 1 (PIT investable universe).

---

## 1.C — Bulk OHLCV fetch and delisting handling

Extend the data layer so first-time universe warmup does not take half an
hour, and so tickers that stopped trading mid-window (delistings, mergers)
do not violate invariants.

**Deliverables**
- `src/data/ohlcv.py`
  * Batched fetch path: when `get_ohlcv` is called with >1 uncached ticker,
    fall through to a single `yf.download(list, ...)` call and split the
    result per ticker. Cache format on disk unchanged.
  * `validate_ohlcv` relaxed on the tail: a ticker with an `out_date` may
    have data ending on or before its `out_date`. Missing rows after the
    delisting are permitted; missing rows in the middle of the active range
    remain a hard error.
- `scripts/warmup_universe.py`: one-line script that resolves the full PIT
  universe, computes the union of all tickers over the window, and calls
  `get_ohlcv` once to warm the cache.
- Progress logging during bulk fetches (batches, ETA).

**Acceptance**
- Warming the full universe from a clean cache completes in under 5 minutes.
- Second run over the same window hits the cache exclusively (0 network
  bytes).
- Fetch of a known delisted ticker (e.g. `YHOO`, delisted June 2017) with
  `end=today` returns rows up to the delisting date and passes invariants.
- Fetch of a ticker never traded (typo like `XXXX_INVALID`) fails loudly, not
  silently.

**References:** ROADMAP §Phase 1 (storage plan, bulk download + incremental).

---

## 1.D — Liquidity filter primitive

Add the filter functions ROADMAP requires. Do **not** apply them by default
for S&P 500 — the index is inherently liquid — but expose them so future
broader universes (S&P 900, Russell 1000, or custom) can layer them on top
of PIT membership.

**Deliverables**
- `src/universe/liquidity.py`
  * `avg_dollar_volume(prices, volume, lookback=20) -> DataFrame` — rolling
    mean of `close * volume` per ticker.
  * `liquidity_mask(prices, volume, min_adv_usd=1e7, min_price=5.0,
    lookback=20) -> DataFrame` — boolean mask (date × ticker) of tickers
    passing both min average dollar volume and min price on each date.
  * Convenience: `get_universe(as_of, prices=None, volume=None,
    liquidity_kwargs=None)` in `pit.py` gains optional filtering (default
    off).

**Acceptance**
- Unit tests on synthetic price/volume data verify the filter picks the
  right tickers under known inputs.
- S&P 500 tickers pass the default filter on every date in the window,
  with no more than 1% failure rate on any single day (sanity check that
  defaults are calibrated for large-cap).

**References:** ROADMAP §Phase 1 (liquidity filter).

---

## 1.E — Ticker-change conventions

Companies rename themselves and change tickers (FB→META in 2022, GOOG-only
before class-B GOOGL introduction, etc.). yfinance typically returns the
full history under the *current* ticker. Document the convention, encode
one or two known cases as tests, and note the edge cases the pipeline does
not handle.

**Deliverables**
- `docs/ticker_changes.md`: short reference listing (a) the convention we
  use — one row per current ticker, back-history under that ticker; (b)
  known S&P 500 renames since 2015; (c) explicitly-unhandled cases: spin-
  offs (Alcoa→Arconic 2016), pure ticker swaps without a merge, and
  ADR/local-share ambiguities.
- Test: fetching META with `start=2015` returns pre-2022 rows (should still
  work — yfinance re-labels).

**Acceptance**
- The doc exists and mentions each edge case.
- The FB→META and any-one-other rename test passes.

---

## 1.F — Re-run end-to-end smoke on the real universe

Repoint `scripts/smoke_phase0.py` (or create `scripts/smoke_phase1.py`) at
the real PIT universe and compare the resulting metric/benchmark table to
Phase 0's table. Survivorship-bias reduction should show up as a concrete,
measurable shift.

**Deliverables**
- Either update `smoke_phase0.py` to iterate the universe as-of each fold
  date (proper PIT), or add a `scripts/smoke_phase1.py` that does so and
  keeps the Phase 0 version frozen for A/B comparison.
- `docs/phase1_results.md`: table comparing Phase 0 smoke output to Phase 1
  smoke output, with a paragraph on what changed and why.

**Acceptance**
- Smoke runs end-to-end on the ~500-ticker universe with no invariant
  failures.
- Benchmark table entries stay finite.
- SPY vs equal_weight gap narrows relative to Phase 0 (specifically:
  equal_weight Sharpe drops noticeably from the prototype's 1.20 toward a
  more realistic ~0.8-1.0 range as survivorship is removed).
- Locked-test audit log remains empty of `locked_test_read` events.

---

## Exit criteria for Phase 1

Phase 1 is done when:

1. All of 1.A–1.F are merged.
2. `uv run pytest` is green including the smoke test on the real universe.
3. `configs/universe.csv` contains real PIT membership (~600-700 distinct
   tickers with meaningful `in_date`/`out_date` values, not empty).
4. `logs/split_audit.jsonl` has zero `locked_test_read` events across the
   entire project history.
5. `docs/phase1_results.md` documents the pre/post smoke comparison and any
   observed changes to the benchmark table.

Only after that does Phase 2 (cross-sectional baseline model) begin.

## Deferred to Phase 1.5 or later

- **Incremental update** (fetch only the missing tail) — the current
  full-refetch-on-miss impl is fine as long as most requests are cache
  hits.
- **Universe extension beyond S&P 500** (S&P 900, Russell 1000, custom
  liquidity-screened universes) — only if Phase 2 shows that 500 names is
  a limiting factor.
- **CUSIP/ISIN as primary key** — for now, ticker is the key, with the
  small residual risk of ticker reuse contaminating a name's history.
  Fixing this properly requires paid data.
- **Point-in-time fundamentals** — Phase 3.5.
