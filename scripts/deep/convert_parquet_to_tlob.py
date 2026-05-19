#!/usr/bin/env python3
"""
convert_parquet_to_tlob.py — Build TLOB-compatible .npy files from the processed
LOB parquet, without re-reading the raw DBN files.

TLOB's published preprocessing (`LOBSTERDataBuilder`) starts from raw LOBSTER
message + orderbook CSVs. We don't have those — our raw input is MBP-10 (book
snapshots, no message-level data). Instead we feed TLOB pre-built .npy arrays
matching the shape its `lobster_load` function expects, and run with
`all_features=False` so message-derived features (which we don't have) are
skipped.

STREAMING + BLOCK SAMPLING
--------------------------
The processed parquet for the large symbols (AMZN, NVDA) is ~200-280M rows.
Loading a whole symbol into a DataFrame OOMs Colab, and even a fully-streamed
.npy would be 20-35 GB — too big for TLOB's `np.load`-based loader. So this
script does two things:

1. Streams the parquet row-group by row-group (bounded RAM).
2. Caps each split via *day-aware strided block sampling*: it keeps K contiguous
   blocks of `--block-len` rows each, distributed evenly across the trading days
   of that split, until the per-split row budget is met. Blocks never straddle a
   day boundary (the parquet concatenates days, and an overnight gap mid-window
   would be a spurious price jump). Within TLOB's flat Dataset, ~`block_len`/seq
   of windows still cross a *block* junction — accepted as minor noise, matching
   the DeepLOB family's subsampling regime (`--max-train-windows`).

Splits whose full row count is already <= budget are kept whole (no blocks).

Per-split output layout (one .npy file per split):
    cols 0       : LEN_ORDER (6)        — dummy zeros (TLOB ignores them in
                                           all_features=False mode)
    cols 6       : 46                   — 40 LOB columns in LOBSTER ordering:
                                           for each level idx in 0..9:
                                             [ask_px_z, ask_sz_z, bid_px_z, bid_sz_z]
    cols 46      : 51                   — 5 label columns ordered
                                           [label_10, label_20, label_50,
                                            label_100, label_1000], matching
                                           TLOB's negative-index convention
                                           (col -5 = h=10, col -1 = h=1000).
    dtype       : float32

A sidecar `meta_{split}.parquet` is written next to each .npy with
`[ts_event, date]` columns aligned to the .npy rows. The training wrapper uses
this to map TLOB's predictions back into the standard predictions.parquet schema.

**Label polarity remap.** Our parquet uses {0=down, 1=stationary, 2=up} with -1
for NaN. TLOB's `labeling()` uses {0=up, 1=stationary, 2=down}. We flip with
`tlob_label = 2 - our_label`, and write `np.inf` for invalid rows so TLOB's
`np.isfinite()` filter drops them.

**Normalization.** Our z-scored prices (`bid_px_z_*`, `ask_px_z_*`, etc.) are
already 5-day rolling-z-scored in process_lob.py — exactly the inputs DeepLOB
consumes. TLOB's `lobster_load` applies no further normalization, so feeding
these values directly gives an apples-to-apples LOB-native comparison.

Usage:
  python scripts/deep/convert_parquet_to_tlob.py \\
    --processed-dir "/Volumes/Mom Drive/Bachelor-Thesis/processed" \\
    --output-dir    "/Volumes/Mom Drive/Bachelor-Thesis/tlob_npy" \\
    --symbols       NVDA \\
    --overwrite

The processed parquet is read-only — no files in `--processed-dir` are
overwritten.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# TLOB constants (mirror github.com/LeonardoBerti00/TLOB/constants.py).
TLOB_LEN_ORDER: int = 6
PRICE_LEVELS: int = 10
LOB_COLS_PER_LEVEL: int = 4  # ask_px, ask_sz, bid_px, bid_sz
LOB_TOTAL_COLS: int = PRICE_LEVELS * LOB_COLS_PER_LEVEL  # 40

# Horizons in TLOB's negative-index convention: col -5 = first listed, -1 = last.
TLOB_HORIZONS: list[int] = [10, 20, 50, 100, 1000]

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

# Streaming row-group batch size (mirrors process_lob.py's STREAM_BATCH_ROWS).
BATCH_ROWS: int = 1_000_000

# Default per-split row budgets and block length for the day-aware sampler.
DEFAULT_BUDGETS: dict[str, int] = {
    "train": 5_000_000,
    "val": 1_500_000,
    "test": 1_500_000,
}
DEFAULT_BLOCK_LEN: int = 6_000


def _lob_col_names() -> list[str]:
    """40 LOB column names in LOBSTER ordering: per level idx 0..9,
    [ask_px_z, ask_sz_z, bid_px_z, bid_sz_z]."""
    cols: list[str] = []
    for i in range(PRICE_LEVELS):
        cols.extend([f"ask_px_z_{i}", f"ask_sz_z_{i}",
                     f"bid_px_z_{i}", f"bid_sz_z_{i}"])
    return cols


def _label_col_names() -> list[str]:
    return [f"label_{h}" for h in TLOB_HORIZONS]


def _build_lob_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return [N, 40] LOB matrix in LOBSTER ordering."""
    cols = _lob_col_names()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Parquet is missing required LOB columns: {missing[:5]}... "
            "Re-run scripts/data_processing/process_lob.py to regenerate."
        )
    return df[cols].to_numpy(dtype=np.float32, copy=False)


def _build_label_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return [N, 5] label matrix with TLOB polarity (0=up, 1=stat, 2=down),
    invalid rows marked as np.inf so TLOB's np.isfinite filter drops them.
    """
    cols = _label_col_names()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Parquet is missing label columns: {missing}")
    raw = df[cols].to_numpy(dtype=np.int8, copy=True)  # {-1, 0, 1, 2}
    out = np.empty(raw.shape, dtype=np.float32)
    invalid = raw == -1
    # Polarity remap: TLOB label = 2 - our_label.  0(down)→2; 1(stat)→1; 2(up)→0
    out[~invalid] = (2 - raw[~invalid]).astype(np.float32)
    out[invalid] = np.inf
    return out


def _scan_day_ranges(
    pf: pq.ParquetFile,
) -> tuple[dict[str, list[tuple[str, int, int]]], int]:
    """Pass 1 — stream only the `split` + `date` columns and record, per split,
    the contiguous global-row range of every trading day.

    Returns ({split: [(date, gstart, gend), ...]}, total_rows). Splits are
    contiguous in the parquet (process_lob.py writes train days, then val, then
    test, all chronologically), so the ranges per split are themselves
    contiguous and chronologically ordered.
    """
    runs: dict[str, list[tuple[str, int, int]]] = {sp: [] for sp in SPLIT_NAMES}
    global_off = 0
    cur_sp: str | None = None
    cur_dt: str | None = None
    cur_start = 0

    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["split", "date"]):
        sp = batch.column("split").to_numpy(zero_copy_only=False)
        dt = batch.column("date").to_numpy(zero_copy_only=False)
        n = len(sp)
        if n == 0:
            continue
        same = (sp[1:] == sp[:-1]) & (dt[1:] == dt[:-1])
        changes = np.flatnonzero(~same) + 1
        seg_starts = [0, *changes.tolist()]
        for ss in seg_starts:
            seg_sp = str(sp[ss])
            seg_dt = str(dt[ss])
            g_lo = global_off + ss
            if cur_sp is None:
                cur_sp, cur_dt, cur_start = seg_sp, seg_dt, g_lo
            elif seg_sp != cur_sp or seg_dt != cur_dt:
                runs.setdefault(cur_sp, []).append((cur_dt, cur_start, g_lo))
                cur_sp, cur_dt, cur_start = seg_sp, seg_dt, g_lo
        global_off += n

    if cur_sp is not None:
        runs.setdefault(cur_sp, []).append((cur_dt, cur_start, global_off))
    return runs, global_off


def _plan_blocks(
    day_ranges: list[tuple[str, int, int]],
    budget: int,
    block_len: int,
) -> list[tuple[int, int]]:
    """Day-aware strided block plan for one split.

    If the split's total rows <= budget, returns a single range covering the
    whole split. Otherwise distributes ~budget/block_len blocks across the
    trading days proportional to day size, places each day's blocks evenly
    within the day (never crossing the day boundary), then merges any
    overlapping blocks.
    """
    if not day_ranges:
        return []
    total = sum(e - s for _, s, e in day_ranges)
    split_start = day_ranges[0][1]
    split_end = day_ranges[-1][2]
    if total <= budget:
        return [(split_start, split_end)]

    k_total = max(1, round(budget / block_len))
    blocks: list[tuple[int, int]] = []
    for _date, s, e in day_ranges:
        day_rows = e - s
        if day_rows <= 0:
            continue
        if day_rows <= block_len:
            blocks.append((s, e))
            continue
        k_day = max(1, round(k_total * day_rows / total))
        if k_day == 1:
            starts = np.array([s], dtype=np.int64)
        else:
            starts = np.linspace(s, e - block_len, k_day).astype(np.int64)
        for bs in starts:
            blocks.append((int(bs), int(bs) + block_len))

    # Merge only *strictly overlapping* blocks (de-duplicates rows when a small
    # day gets several blocks that overlap). Blocks that merely *touch* — e.g.
    # the last block of one day and the first of the next, meeting exactly at a
    # day boundary — are left separate so no single block entry spans a day.
    blocks.sort()
    merged: list[tuple[int, int]] = []
    for bs, be in blocks:
        if merged and bs < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], be))
        else:
            merged.append((bs, be))
    return merged


def _convert_symbol(
    processed_parquet: Path,
    out_dir: Path,
    symbol: str,
    budgets: dict[str, int],
    block_len: int,
) -> dict[str, dict]:
    """Stream one symbol's parquet, apply day-aware block sampling, write per-split
    .npy + meta sidecar. Bounded RAM: one batch + the (capped) accumulator."""
    pf = pq.ParquetFile(str(processed_parquet))

    # ── Pass 1: per-split day ranges ─────────────────────────────────────────
    print("  [pass 1] scanning split/date ranges...", flush=True)
    day_ranges, total_rows = _scan_day_ranges(pf)
    for sp in SPLIT_NAMES:
        n_days = len(day_ranges.get(sp, []))
        n_rows = sum(e - s for _, s, e in day_ranges.get(sp, []))
        print(f"    {sp}: {n_days} days, {n_rows:,} rows", flush=True)

    # ── Block plan per split ────────────────────────────────────────────────
    kept_ranges: dict[str, list[tuple[int, int]]] = {}
    plan_summary: dict[str, dict] = {}
    for sp in SPLIT_NAMES:
        dr = day_ranges.get(sp, [])
        avail = sum(e - s for _, s, e in dr)
        blocks = _plan_blocks(dr, budgets[sp], block_len)
        kept = sum(e - s for s, e in blocks)
        kept_ranges[sp] = blocks
        plan_summary[sp] = {
            "available_rows": int(avail),
            "kept_rows": int(kept),
            "n_blocks": len(blocks),
            "budget": int(budgets[sp]),
            "capped": bool(avail > budgets[sp]),
        }
        tag = "block-sampled" if avail > budgets[sp] else "kept whole"
        print(f"    {sp}: {tag} → {kept:,} rows in {len(blocks)} block(s)",
              flush=True)

    # ── Pass 2: stream + extract kept rows ──────────────────────────────────
    needed = (
        ["ts_event", "date", "split"]
        + _lob_col_names()
        + _label_col_names()
    )
    out_chunks: dict[str, list[np.ndarray]] = {sp: [] for sp in SPLIT_NAMES}
    meta_chunks: dict[str, list[pd.DataFrame]] = {sp: [] for sp in SPLIT_NAMES}
    class_counts: dict[str, np.ndarray] = {
        sp: np.zeros(3, dtype=np.int64) for sp in SPLIT_NAMES
    }

    print("  [pass 2] streaming + extracting kept blocks...", flush=True)
    global_off = 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=needed):
        n = batch.num_rows
        if n == 0:
            continue
        b_lo, b_hi = global_off, global_off + n
        df = None  # lazily materialize only if this batch overlaps a kept range
        for sp in SPLIT_NAMES:
            for rs, re in kept_ranges[sp]:
                lo = max(rs, b_lo)
                hi = min(re, b_hi)
                if lo >= hi:
                    continue
                if df is None:
                    df = batch.to_pandas()
                sub = df.iloc[lo - b_lo:hi - b_lo]
                lob = _build_lob_matrix(sub)            # [m, 40]
                lbl = _build_label_matrix(sub)          # [m, 5]
                head = np.zeros((len(sub), TLOB_LEN_ORDER), dtype=np.float32)
                out_chunks[sp].append(
                    np.concatenate([head, lob, lbl], axis=1)
                )
                meta_chunks[sp].append(
                    sub[["ts_event", "date"]].reset_index(drop=True)
                )
                # h=10 class distribution among valid rows (sanity check)
                col10 = lbl[:, 0]
                valid = col10[np.isfinite(col10)].astype(np.int64)
                for c in (0, 1, 2):
                    class_counts[sp][c] += int((valid == c).sum())
        global_off += n

    # ── Write outputs ────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_cols = TLOB_LEN_ORDER + LOB_TOTAL_COLS + len(TLOB_HORIZONS)
    for sp in SPLIT_NAMES:
        if not out_chunks[sp]:
            print(f"  {sp}: 0 rows — skipping", flush=True)
            continue
        arr = np.concatenate(out_chunks[sp], axis=0)
        if arr.shape[1] != expected_cols:
            raise AssertionError(
                f"{sp}.npy has {arr.shape[1]} cols, expected {expected_cols}"
            )
        np.save(out_dir / f"{sp}.npy", arr)

        meta_df = pd.concat(meta_chunks[sp], ignore_index=True)
        meta_table = pa.table({
            "ts_event": pa.array(meta_df["ts_event"].to_numpy()),
            "date":     pa.array(meta_df["date"].astype(str).to_numpy()),
        })
        pq.write_table(meta_table, str(out_dir / f"meta_{sp}.parquet"),
                       compression="snappy")

        cc = class_counts[sp]
        print(
            f"  {sp}: {arr.shape[0]:,} rows → {sp}.npy "
            f"[{arr.shape[1]} cols, {arr.nbytes / 1e6:.0f} MB]  "
            f"h=10 class dist (TLOB-polarity): "
            f"{{0:{cc[0]}, 1:{cc[1]}, 2:{cc[2]}}}",
            flush=True,
        )

    meta_json = {
        "schema_version": "2",
        "symbol": symbol,
        "source_parquet": str(processed_parquet.resolve()),
        "source_parquet_size_bytes": processed_parquet.stat().st_size,
        "total_source_rows": int(total_rows),
        "tlob_len_order": TLOB_LEN_ORDER,
        "tlob_horizons": TLOB_HORIZONS,
        "lob_col_order": "per_level_[ask_px_z, ask_sz_z, bid_px_z, bid_sz_z]_lvl0..9",
        "label_polarity": "TLOB (0=up, 1=stat, 2=down) — remapped from parquet's 2=up convention",
        "invalid_label_sentinel": "np.inf",
        "sampling": "day-aware strided block sampling",
        "block_len": int(block_len),
        "budgets": {k: int(v) for k, v in budgets.items()},
        "plan": plan_summary,
        "conversion_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "conversion_meta.json").write_text(json.dumps(meta_json, indent=2))
    return plan_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--processed-dir", type=Path, required=True,
                        help="Root directory of process_lob.py output "
                             "(read-only; not modified).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination directory for TLOB .npy files. "
                             "One subdirectory per symbol will be created.")
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="Symbols to convert (default: all subdirs of "
                             "--processed-dir).")
    parser.add_argument("--train-budget", type=int, default=DEFAULT_BUDGETS["train"],
                        dest="train_budget",
                        help="Max rows kept for the train split (day-aware "
                             "block sampling caps to this).")
    parser.add_argument("--val-budget", type=int, default=DEFAULT_BUDGETS["val"],
                        dest="val_budget")
    parser.add_argument("--test-budget", type=int, default=DEFAULT_BUDGETS["test"],
                        dest="test_budget")
    parser.add_argument("--block-len", type=int, default=DEFAULT_BLOCK_LEN,
                        dest="block_len",
                        help="Contiguous block length (rows) for the sampler. "
                             "Larger = fewer block-junction windows, coarser "
                             "coverage of the period.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing .npy files. By default the "
                             "script aborts if outputs already exist.")
    args = parser.parse_args()

    budgets = {
        "train": args.train_budget,
        "val": args.val_budget,
        "test": args.test_budget,
    }

    if args.symbols is None:
        args.symbols = sorted(
            d.name for d in args.processed_dir.iterdir() if d.is_dir()
        )
    print(f"Processing symbols: {args.symbols}", flush=True)
    print(f"Output dir:         {args.output_dir}", flush=True)
    print(f"Budgets:            {budgets}  block_len={args.block_len}", flush=True)

    for symbol in args.symbols:
        print(f"\n{'='*60}")
        print(f"Symbol: {symbol}")
        print(f"{'='*60}")
        src = args.processed_dir / symbol / "features_labels.parquet"
        if not src.exists():
            print(f"  SKIP: {src} not found", flush=True)
            continue
        out_dir = args.output_dir / symbol
        existing = [p.name for p in out_dir.glob("*.npy")] if out_dir.exists() else []
        if existing and not args.overwrite:
            print(
                f"  SKIP: {out_dir} already contains {existing}. "
                "Use --overwrite to regenerate.",
                flush=True,
            )
            continue
        _convert_symbol(src, out_dir, symbol, budgets, args.block_len)

    print("\nDone.")


if __name__ == "__main__":
    main()
