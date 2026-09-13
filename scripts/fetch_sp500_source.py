"""Fetch the S&P 500 PIT membership source CSV.

Downloads `sp500_ticker_start_end.csv` from the `fja05680/sp500` GitHub
repository and writes it to `configs/sp500_ticker_start_end.csv` with a
header comment recording the fetch date and source URL. This is a one-off
manual operation — the pipeline does not depend on GitHub at runtime.

Rerun this script when refreshing membership data for a new phase or when
the upstream repository publishes an update. Review the diff before
committing.

Usage: `uv run python scripts/fetch_sp500_source.py`
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from datetime import date
from pathlib import Path

SOURCE_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "sp500_ticker_start_end.csv"
)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "configs" / "sp500_ticker_start_end.csv"
USER_AGENT = "xs_alpha research project (github.com/affogato15/xs_alpha)"


def fetch_source(url: str = SOURCE_URL) -> str:
    """Return the raw CSV body of the upstream source."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def write_frozen_snapshot(body: str, out_path: Path, fetched_on: date, source_url: str) -> None:
    """Write the CSV to disk prefixed with a header comment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# xs_alpha frozen snapshot of {source_url}\n"
        f"# fetched: {fetched_on.isoformat()}\n"
        f"# schema: ticker, start_date, end_date (empty end_date = still in index)\n"
    )
    out_path.write_text(header + body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=SOURCE_URL, help="Source CSV URL")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Destination path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args(argv)

    print(f"Fetching {args.url} ...")
    body = fetch_source(args.url)
    n_lines = body.count("\n")
    print(f"  received {len(body):,} bytes ({n_lines} lines)")

    write_frozen_snapshot(body, args.out, fetched_on=date.today(), source_url=args.url)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
