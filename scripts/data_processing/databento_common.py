"""Shared Databento request parameters and argparse helpers."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import databento as db

# Candidate equity orderbook sources (verify entitlement via discover).
DEFAULT_CANDIDATE_DATASETS: tuple[str, ...] = ("DBEQ.MAX", "DBEQ.BOOK", "XNAS.ITCH")


@dataclass(frozen=True)
class RangeRequest:
    dataset: str
    start: str
    end: str
    symbols: list[str]
    schema: str
    stype_in: str = "raw_symbol"
    limit: int | None = None


def historical_client() -> db.Historical:
    key = os.environ.get("DATABENTO_API_KEY")
    if not key or not key.strip():
        raise SystemExit(
            "Set DATABENTO_API_KEY in the environment or in a .env file "
            "(see .env.example)."
        )
    return db.Historical(key=key.strip())


def add_range_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dataset",
        required=True,
        help="Dataset code, e.g. XNAS.ITCH",
    )
    p.add_argument(
        "--start",
        required=True,
        help="Inclusive start (UTC), e.g. 2024-06-03T13:30:00",
    )
    p.add_argument(
        "--end",
        required=True,
        help="Exclusive end (UTC), e.g. 2024-06-03T20:00:00",
    )
    p.add_argument(
        "--symbols",
        required=True,
        help="Comma-separated tickers, e.g. AAPL,MSFT",
    )
    p.add_argument(
        "--schema",
        default="mbp-10",
        help="Order book class: mbo, mbp-10, mbp-1 (default: mbp-10)",
    )
    p.add_argument(
        "--stype-in",
        default="raw_symbol",
        dest="stype_in",
        help="Input symbology (default: raw_symbol)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max records (must match download if used)",
    )


def parse_symbols(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def range_request_from_args(ns: argparse.Namespace) -> RangeRequest:
    return RangeRequest(
        dataset=ns.dataset,
        start=ns.start,
        end=ns.end,
        symbols=parse_symbols(ns.symbols),
        schema=ns.schema,
        stype_in=ns.stype_in,
        limit=ns.limit,
    )
