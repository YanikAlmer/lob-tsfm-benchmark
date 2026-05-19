#!/usr/bin/env python3
"""
validate_processed.py — Sanity-check output of process_lob.py.

Usage:
  python scripts/validate_processed.py --processed-dir "/path/to/processed"
  python scripts/validate_processed.py --processed-dir "/path/to/processed" --symbol ARM

Exits with code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

HORIZONS = [10, 20, 50, 100, 1000]
PRICE_LEVELS = 10

REQUIRED_PARQUET = (
    ["ts_event", "mid_raw", "split", "date"]
    + [f"bid_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_sz_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_sz_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_vol_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_vol_{i}" for i in range(PRICE_LEVELS)]
    + ["mid", "spread"]
    + [f"imb_{i}" for i in range(PRICE_LEVELS)]
    + [f"ret_{h}" for h in HORIZONS]
    + [f"label_{h}" for h in HORIZONS]
)


def validate_symbol(root: Path, symbol: str) -> list[str]:
    errors: list[str] = []
    sym_dir = root / symbol
    pq_path = sym_dir / "features_labels.parquet"
    stats_path = sym_dir / "stats.json"

    if not sym_dir.is_dir():
        return [f"{symbol}: missing directory {sym_dir}"]
    if not pq_path.exists():
        errors.append(f"{symbol}: missing {pq_path.name}")
        return errors
    if not stats_path.exists():
        errors.append(f"{symbol}: missing stats.json")

    pf = pq.ParquetFile(str(pq_path))
    cols = set(pf.schema_arrow.names)
    for c in REQUIRED_PARQUET:
        if c not in cols:
            errors.append(f"{symbol}: parquet missing column {c!r}")

    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)
        gh = stats.get("gamma_thresholds", {})
        for h in HORIZONS:
            if str(h) not in gh:
                errors.append(f"{symbol}: stats.json missing gamma_thresholds[{h}]")
        sc = stats.get("split_counts", {})
        if not sc:
            errors.append(f"{symbol}: stats.json has empty split_counts")

    n_rows = pf.metadata.num_rows
    if n_rows < 1:
        errors.append(f"{symbol}: parquet has zero rows")

    return errors


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--symbol", type=str, default=None, help="Only check this symbol")
    args = p.parse_args()

    root: Path = args.processed_dir
    if not root.is_dir():
        print(f"ERROR: not a directory: {root}", file=sys.stderr)
        sys.exit(1)

    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = sorted(
            d.name for d in root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )

    if not symbols:
        print(f"ERROR: no symbol subdirs under {root}", file=sys.stderr)
        sys.exit(1)

    all_errors: list[str] = []
    for sym in symbols:
        all_errors.extend(validate_symbol(root, sym))

    if all_errors:
        print("FAILED:", file=sys.stderr)
        for e in all_errors:
            print(f"  {e}", file=sys.stderr)
        sys.exit(1)

    print(f"OK: {len(symbols)} symbol(s) under {root}")
    for sym in symbols:
        pq_path = root / sym / "features_labels.parquet"
        pf = pq.ParquetFile(str(pq_path))
        print(f"  {sym}: {pf.metadata.num_rows:,} rows")


if __name__ == "__main__":
    main()
