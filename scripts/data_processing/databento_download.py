#!/usr/bin/env python3
"""Download historical DBN for the same RangeRequest parameters used in quote."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from databento_common import (  # noqa: E402
    add_range_arguments,
    historical_client,
    range_request_from_args,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_range_arguments(parser)
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="Output .dbn path (parent directory is created if needed)",
    )
    parser.add_argument(
        "--stype-out",
        default="instrument_id",
        dest="stype_out",
        help="Output symbology (default: instrument_id)",
    )
    args = parser.parse_args()
    req = range_request_from_args(args)

    out: Path = args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    print(
        "Cost preview (no download). Request:",
        json.dumps(
            {
                "dataset": req.dataset,
                "start": req.start,
                "end": req.end,
                "symbols": req.symbols,
                "schema": req.schema,
                "stype_in": req.stype_in,
                "stype_out": args.stype_out,
                "limit": req.limit,
                "path": str(out),
            },
            indent=2,
        ),
    )

    client = historical_client()
    kw = dict(
        dataset=req.dataset,
        start=req.start,
        end=req.end,
        symbols=req.symbols,
        schema=req.schema,
        stype_in=req.stype_in,
        limit=req.limit,
    )
    cost = client.metadata.get_cost(**kw)
    size_b = client.metadata.get_billable_size(**kw)
    count = client.metadata.get_record_count(**kw)
    print(f"get_cost (USD):           {cost}")
    print(f"get_billable_size (bytes): {size_b}")
    print(f"get_record_count:         {count}")
    print("\nNot downloading. Remove the cost-preview guard in databento_download.py to proceed.")


if __name__ == "__main__":
    main()
