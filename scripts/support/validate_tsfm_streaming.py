#!/usr/bin/env python3
"""Sanity-check: streaming loader vs legacy load_symbol_data + build_signal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from run_tsfm import (
    SignalType,
    build_signal,
    load_signal_array,
    load_skeleton,
    load_symbol_data,
)

ALL_SIGNALS: list[SignalType] = [
    "mid",
    "ret",
    "mid_z",
    "spread",
    "ofi",
    "ofi_0",
    "imb",
    "imb_0",
    "price_impact",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--symbol", type=str, required=True)
    p.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance for np.allclose (default 1e-4; ofi sums differ at float32 ULP).",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance for np.allclose (default 1e-5).",
    )
    args = p.parse_args()

    df, _ = load_symbol_data(args.processed_dir, args.symbol)
    skel, _ = load_skeleton(args.processed_dir, args.symbol, keep_last_days=None)
    if skel.n_rows != len(df):
        print(f"Row count mismatch: skeleton {skel.n_rows} vs df {len(df)}", file=sys.stderr)
        return 1

    failed = False
    for sig in ALL_SIGNALS:
        ref = build_signal(df, sig)
        got = load_signal_array(skel, sig)
        ok = np.allclose(ref, got, rtol=args.rtol, atol=args.atol, equal_nan=True)
        if ok:
            print(f"OK   {sig}")
        else:
            diff = float(np.nanmax(np.abs(ref.astype(np.float64) - got.astype(np.float64))))
            print(f"FAIL {sig}  max_abs_diff={diff:.6g}")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
