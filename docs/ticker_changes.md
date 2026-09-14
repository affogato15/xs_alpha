# Ticker changes and conventions

Companies rename themselves and swap tickers. yfinance's convention is to
return the full price history under the **current** ticker; the old ticker
either serves as an alias (rare) or, more commonly, gets reassigned to
whatever new company later claims that symbol. This document records the
convention we adopt, the S&P 500 renames since 2015 that touch our
universe, and the cases the pipeline does **not** currently handle.

## Convention

For OHLCV lookup, one row per **current** ticker holding the full back-
history of the underlying business. In practice this is what yfinance
gives us:

- `get_ohlcv(["META"], start=2015-01-01, end=today)` returns 2015-onwards
  rows, seamlessly including the pre-2022 Facebook (FB) history.
- `get_ohlcv(["GOOG"], start=2015-01-01, end=today)` returns full history
  since Class C introduction in 2014.

The frozen PIT source (`configs/sp500_ticker_start_end.csv`), which comes
from `fja05680/sp500`, uses a different convention: it keeps **two rows**
across a rename, one closing on the rename date under the old ticker and a
new row opening under the new ticker (see FB → META below). Our
normalisation preserves this. This creates a **known gap**: on dates the
PIT table lists the ticker as `FB`, yfinance no longer serves FB's
historical Facebook data — it serves whichever unrelated business now
holds the `FB` symbol. Section "Known limitations" below.

## Known S&P 500 renames touching our window

| Old ticker | New ticker | Effective date | Notes |
|---|---|---|---|
| KRFT | KHC | 2015-07-03 | Kraft Foods Group + Heinz → Kraft Heinz |
| PCLN | BKNG | 2018-02-27 | Priceline Group → Booking Holdings |
| DWDP | (split) | 2019-04-02 | DowDuPont → DOW / DD / CTVA (Phase 1.5+ concern) |
| DPS | KDP | 2018-07-10 | Dr Pepper Snapple → Keurig Dr Pepper |
| CBS | VIAC | 2019-12-05 | CBS + Viacom → ViacomCBS (later VIAC/VIACA → PARA) |
| VIAC | PARA | 2022-02-16 | ViacomCBS → Paramount Global |
| ANTM | ELV | 2022-06-28 | Anthem → Elevance Health |
| **FB** | **META** | **2022-06-09** | Facebook Inc → Meta Platforms Inc |
| SIVB | (delisted) | 2023-03-17 | Silicon Valley Bank collapse |
| FRC | (delisted) | 2023-05-01 | First Republic Bank collapse |
| ATVI | (acquired) | 2023-10-13 | Activision Blizzard → Microsoft |

Renames vs delistings both surface as `end_date` in the PIT source. The
distinction matters because on renames the underlying business continues
under the new ticker — for OHLCV lookup, we prefer the new ticker.

## Known limitations (unhandled cases)

### 1. Ticker reuse after rename

When a company frees a ticker (FB in 2022) and yfinance later reassigns it
to an unrelated business (some new "FB" from 2025+), our cache for the
old symbol contains the **wrong** company's data. The PIT table still
lists `FB` as a member 2015-01-01 → 2022-06-09. During that window, a
`get_ohlcv(["FB"], ...)` call now returns either empty (if the reuse
hasn't started yet) or the wrong company's rows. Facebook's actual
2015-2022 history is only reachable via `META`.

**Impact**: any strategy that iterates the PIT universe by ticker gets a
Facebook-shaped hole in 2015-2022. Concretely: our Phase 1 warmup cached
`FB` as 305 rows from 2025-06-26 (the reuse), and `META` as 2940 rows
from 2015-01-02 (full history including FB era). So the FB rows in the
warmed cache are for a **different company** than the PIT table thinks.

**Workaround for Phase 1**: none in code. Users should be aware that pre-
2022 backtests miss Facebook. The correct fix is a **rename map**
(`FB → META` since 2022-06-09) applied at OHLCV lookup time — join the
old ticker's PIT rows to the new ticker's price series. Deferred to a
followup task; not in the 1.F acceptance criteria.

### 2. Spin-offs

DowDuPont split into three tickers in 2019 (DOW, DD, CTVA). The PIT
source represents this as multiple new rows appearing on 2019-04-02.
Aligning back to a pre-split "DWDP" position is not automatic. For a
long-only equity strategy this is usually fine (each of the three
successor tickers gets treated as an independent equity from its
inception), but any strategy that tries to bridge continuity across a
spin-off is on its own.

### 3. Class share ambiguity

Alphabet has both GOOG (Class C, no voting) and GOOGL (Class A, voting).
The PIT source keeps them as two rows. Both are usually in the S&P 500
simultaneously. Treating them as independent tickers (as we do) is
consistent with how they trade — Alphabet is unusual but not broken.

### 4. ADRs and local-share ambiguity

Some cross-listed names have both a US ADR and a home-country share.
yfinance generally serves the US-listed symbol only, which is what we
want. No documented issues in our current universe.

### 5. Symbol reformatting

`BRK.B` (Berkshire Hathaway Class B) in the PIT source becomes `BRK-B`
in some yfinance queries. Our cache treats `BRK.B` and `BRK-B` as
distinct filenames but yfinance's batch downloader accepts the dotted
form. Monitor if any invariant failures surface.
