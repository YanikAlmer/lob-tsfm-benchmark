#!/usr/bin/env python3
"""Discover entitled datasets and quote USD cost / billable size / record count."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from databento_common import (  # noqa: E402
    DEFAULT_CANDIDATE_DATASETS,
    RangeRequest,
    add_range_arguments,
    historical_client,
    parse_symbols,
    range_request_from_args,
)


def cmd_discover(args: argparse.Namespace) -> None:
    client = historical_client()
    datasets = list(args.datasets) if args.datasets else list(DEFAULT_CANDIDATE_DATASETS)

    if args.list_catalog:
        catalog = client.metadata.list_datasets()
        print("metadata.list_datasets():")
        print(json.dumps(catalog, indent=2))

    for ds in datasets:
        print(f"\n=== {ds} ===")
        try:
            r = client.metadata.get_dataset_range(dataset=ds)
            print("get_dataset_range:", json.dumps(r, indent=2))
        except Exception as e:
            print(f"get_dataset_range failed: {e}")
            continue
        try:
            schemas = client.metadata.list_schemas(dataset=ds)
            print("list_schemas:", schemas)
        except Exception as e:
            print(f"list_schemas failed: {e}")


def cmd_quote(args: argparse.Namespace) -> None:
    client = historical_client()
    req = range_request_from_args(args)
    _print_quote(client, req)


def _print_quote(client, req: RangeRequest) -> None:
    kw = dict(
        dataset=req.dataset,
        start=req.start,
        end=req.end,
        symbols=req.symbols,
        schema=req.schema,
        stype_in=req.stype_in,
        limit=req.limit,
    )
    print("Request:", json.dumps({**kw, "symbols": req.symbols}, indent=2))
    cost = client.metadata.get_cost(**kw)
    size_b = client.metadata.get_billable_size(**kw)
    count = client.metadata.get_record_count(**kw)
    print(f"get_cost (USD):           {cost}")
    print(f"get_billable_size (bytes): {size_b}")
    print(f"get_record_count:         {count}")


def cmd_quote_all(args: argparse.Namespace) -> None:
    """Quote the same time range/symbols/schema against each candidate dataset."""
    client = historical_client()
    datasets = list(args.datasets) if args.datasets else list(DEFAULT_CANDIDATE_DATASETS)
    base = RangeRequest(
        dataset="",
        start=args.start,
        end=args.end,
        symbols=parse_symbols(args.symbols),
        schema=args.schema,
        stype_in=args.stype_in,
        limit=args.limit,
    )
    for ds in datasets:
        print(f"\n--- {ds} ---")
        try:
            client.metadata.get_dataset_range(dataset=ds)
        except Exception as e:
            print(f"skip (range unavailable): {e}")
            continue
        req = RangeRequest(
            dataset=ds,
            start=base.start,
            end=base.end,
            symbols=base.symbols,
            schema=base.schema,
            stype_in=base.stype_in,
            limit=base.limit,
        )
        try:
            _print_quote(client, req)
        except Exception as e:
            print(f"quote failed: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Dataset range + schemas for candidates")
    p_disc.add_argument(
        "datasets",
        nargs="*",
        help=f"Datasets to check (default: {', '.join(DEFAULT_CANDIDATE_DATASETS)})",
    )
    p_disc.add_argument(
        "--list-catalog",
        action="store_true",
        help="Also print metadata.list_datasets() (can be long)",
    )
    p_disc.set_defaults(func=cmd_discover)

    p_quote = sub.add_parser("quote", help="Cost / size / count for one dataset")
    add_range_arguments(p_quote)
    p_quote.set_defaults(func=cmd_quote)

    p_all = sub.add_parser(
        "quote-all",
        help="Same window as quote, but run against DBEQ.MAX, DBEQ.BOOK, XNAS.ITCH",
    )
    p_all.add_argument(
        "--datasets",
        nargs="*",
        help="Override candidate datasets (default: DBEQ.MAX DBEQ.BOOK XNAS.ITCH)",
    )
    p_all.add_argument("--start", required=True)
    p_all.add_argument("--end", required=True)
    p_all.add_argument("--symbols", required=True)
    p_all.add_argument("--schema", default="mbp-10")
    p_all.add_argument("--stype-in", default="raw_symbol", dest="stype_in")
    p_all.add_argument("--limit", type=int, default=None)
    p_all.set_defaults(func=cmd_quote_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
