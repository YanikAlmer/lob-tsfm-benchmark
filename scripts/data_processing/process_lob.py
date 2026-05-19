#!/usr/bin/env python3
"""
process_lob.py — Limit Order Book feature engineering and label generation.

Implements Paper 1 (Lucchese, Pakkanen & Veraart, IIF 2024 / arXiv 2211.13777)
methodology exactly on Databento XNAS.ITCH MBP-10 data.

Output per symbol contains all features required by all three model families:
  deepLOB  — 40 cols: bid/ask price + size at 10 levels (5-day z-scored)
  deepOF   — 20 cols: bid_ofi + ask_ofi at 10 levels separately (5-day z-scored)
  deepVOL  — 20 cols: individual bid/ask level volumes in paper ordering (raw, DataLoader max-scales)
  shared   — 12 cols: mid, spread, imb_0..9 (5-day z-scored)
  labels   —  9 x 2: ret_h (raw centered return) + label_h (0/1/2/-1) per horizon

Pipeline (2-pass):
  Pass 1: load every day → compute raw features → record per-day (mean,std,count)
           → for training days: accumulate subsampled centered returns for γ
  (in-memory): compute symmetric γ thresholds; compute 5-day trailing norm stats
  Pass 2: load every day → compute raw features → normalize → label → write Parquet

Usage
-----
# Full run (all symbols):
python scripts/process_lob.py \\
  --input-dirs \\
    "/Volumes/Mom Drive/Bachelor-Thesis/XNAS-20260328-ERQ4PKDLEA/decompressed" \\
    "/Volumes/Mom Drive/Bachelor-Thesis/XNAS-20260328-SWK3YBJCFY" \\
  --output-dir "/Volumes/Mom Drive/Bachelor-Thesis/processed" \\
  --no-cache

# Dry-run (3 days, NVDA only):
python scripts/process_lob.py \\
  --input-dirs ... --output-dir ... --max-days 3 --symbols NVDA --no-cache
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import databento as db
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Constants ──────────────────────────────────────────────────────────────────

PRICE_LEVELS: int = 10
HORIZONS: list[int] = [10, 20, 50, 100, 1000]
SMOOTH_K: int = 5           # Paper 1: centered window half-width (2k+1 = 11 events)
NORM_DAYS: int = 5          # Paper 1: trailing trading-day window for z-score stats

# deepLOB: raw price and size columns before z-scoring
LOB_RAW_COLS: list[str] = (
    [f"bid_px_raw_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_px_raw_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_sz_raw_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_sz_raw_{i}" for i in range(PRICE_LEVELS)]
)
# deepLOB: z-scored output names (1-to-1 with LOB_RAW_COLS)
LOB_ZSCORE_COLS: list[str] = (
    [f"bid_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_sz_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_sz_z_{i}" for i in range(PRICE_LEVELS)]
)

# deepOF: bid and ask order flow columns (z-scored)
OF_COLS: list[str] = (
    [f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]
)

# deepVOL: individual level volume columns in paper ordering (raw — no z-scoring)
# ordering: (s^W_b,...,s^1_b, s^1_a,...,s^W_a) = bid farthest→closest, ask closest→farthest
DEEPVOL_COLS: list[str] = (
    [f"bid_vol_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_vol_{i}" for i in range(PRICE_LEVELS)]
)

# Shared derived features (z-scored)
SHARED_COLS: list[str] = ["mid", "spread"] + [f"imb_{i}" for i in range(PRICE_LEVELS)]

# All columns that get 5-day z-scoring (raw intermediate names → z-scored output names)
# LOB raw cols use a rename; OF and shared cols are normalized in-place
ZSCORE_INPLACE_COLS: list[str] = OF_COLS + SHARED_COLS   # 32 cols, normalized by name

# Session window: 13:30–20:00 UTC (NYSE/NASDAQ regular session)
_SESSION_START_MIN: int = 13 * 60 + 30
_SESSION_END_MIN: int = 20 * 60

# Pattern for daily DBN files (excludes macOS resource forks starting with ._)
_DBN_PATTERN: re.Pattern = re.compile(r"^xnas-itch-(\d{8})\.mbp-10\.dbn$")


# ── Section 1: File discovery ──────────────────────────────────────────────────

def discover_dbn_files(input_dirs: list[Path]) -> list[tuple[str, list[Path]]]:
    """Scan input dirs for xnas-itch-YYYYMMDD.mbp-10.dbn files, sorted by date."""
    date_to_paths: dict[str, list[Path]] = defaultdict(list)
    for d in input_dirs:
        for f in sorted(d.iterdir()):
            if f.name.startswith("._"):
                continue
            m = _DBN_PATTERN.match(f.name)
            if m:
                date_to_paths[m.group(1)].append(f)
    return sorted(date_to_paths.items(), key=lambda x: x[0])


def assign_splits(
    day_entries: list[tuple[str, list[Path]]],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> dict[str, str]:
    """Chronological time-based split: first 60% train, next 20% val, last 20% test."""
    n = len(day_entries)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    result: dict[str, str] = {}
    for i, (date_str, _) in enumerate(day_entries):
        if i < n_train:
            result[date_str] = "train"
        elif i < n_train + n_val:
            result[date_str] = "val"
        else:
            result[date_str] = "test"
    return result


# ── Section 2: Data loading ────────────────────────────────────────────────────

def _filter_session(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["ts_event"]
    minutes = ts.dt.hour * 60 + ts.dt.minute
    mask = (minutes >= _SESSION_START_MIN) & (minutes < _SESSION_END_MIN)
    return df.loc[mask].copy()


def load_session_df(paths: list[Path]) -> pd.DataFrame:
    """Load one or more DBN files, concatenate, filter to 13:30-20:00 UTC.

    to_df() defaults: price_type='float' (fixed-point → USD, do NOT /1e9),
    map_symbols=True (populates 'symbol' col), pretty_ts=True (datetime64 UTC).
    """
    frames = [db.DBNStore.from_file(p).to_df() for p in paths]
    combined = pd.concat(frames, ignore_index=False)
    if "ts_event" not in combined.columns:
        combined = combined.reset_index()
    return _filter_session(combined)


# ── Section 3: Raw feature computation (no normalization) ─────────────────────

def compute_mid_and_spread(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'mid' and 'spread' columns (prices already in USD from to_df)."""
    df = df.copy()
    df["mid"] = (df["bid_px_00"] + df["ask_px_00"]) / 2.0
    df["spread"] = df["ask_px_00"] - df["bid_px_00"]
    return df


def compute_imbalances(df: pd.DataFrame) -> pd.DataFrame:
    """Add imb_0..9: (bid_sz_i - ask_sz_i) / (bid_sz_i + ask_sz_i), 0 if empty."""
    df = df.copy()
    for i in range(PRICE_LEVELS):
        col = f"{i:02d}"
        b = df[f"bid_sz_{col}"].astype(float)
        a = df[f"ask_sz_{col}"].astype(float)
        denom = b + a
        df[f"imb_{i}"] = np.where(denom > 0, (b - a) / denom, 0.0)
    return df


def compute_ofi(df: pd.DataFrame) -> pd.DataFrame:
    """Add bid_ofi_0..9 and ask_ofi_0..9 separately (Cont et al. 2014).

    deepOF (Paper 1) uses bid and ask order flows as distinct features, not combined.

        bid_ofi_i = +bid_sz_i          if bid_px_i rose
                  = bid_sz_i−prev       if bid_px_i unchanged
                  = −prev_bid_sz_i      if bid_px_i fell

        ask_ofi_i = −ask_sz_i          if ask_px_i fell
                  = −(ask_sz_i−prev)    if ask_px_i unchanged
                  = +prev_ask_sz_i      if ask_px_i rose

    Row 0 (day boundary) set to 0.0 for both bid and ask.
    """
    df = df.reset_index(drop=True)
    for i in range(PRICE_LEVELS):
        col = f"{i:02d}"
        bid_px = df[f"bid_px_{col}"]
        ask_px = df[f"ask_px_{col}"]
        bid_sz = df[f"bid_sz_{col}"].astype(float)
        ask_sz = df[f"ask_sz_{col}"].astype(float)

        bp_prev = bid_px.shift(1)
        bs_prev = bid_sz.shift(1)
        ap_prev = ask_px.shift(1)
        as_prev = ask_sz.shift(1)

        bid_ofi = np.where(
            bid_px > bp_prev, bid_sz,
            np.where(bid_px == bp_prev, bid_sz - bs_prev, -bs_prev),
        ).astype(float)
        ask_ofi = np.where(
            ask_px < ap_prev, ask_sz,
            np.where(ask_px == ap_prev, ask_sz - as_prev, -as_prev),
        ).astype(float)

        bid_ofi[0] = 0.0
        ask_ofi[0] = 0.0
        df[f"bid_ofi_{i}"] = bid_ofi
        df[f"ask_ofi_{i}"] = ask_ofi
    return df


def compute_lob_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add bid_px_raw_0..9, ask_px_raw_0..9, bid_sz_raw_0..9, ask_sz_raw_0..9.

    These 40 raw columns are z-scored in pass 2 and stored as bid_px_z_i etc.
    for the deepLOB model family.
    """
    df = df.copy()
    for i in range(PRICE_LEVELS):
        col = f"{i:02d}"
        df[f"bid_px_raw_{i}"] = df[f"bid_px_{col}"]
        df[f"ask_px_raw_{i}"] = df[f"ask_px_{col}"]
        df[f"bid_sz_raw_{i}"] = df[f"bid_sz_{col}"].astype(float)
        df[f"ask_sz_raw_{i}"] = df[f"ask_sz_{col}"].astype(float)
    return df


def compute_deepvol_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add bid_vol_0..9 and ask_vol_0..9: individual level volumes in paper ordering.

    Paper 1 (deepVOL) organizes the L2 volume vector as:
        (s^W_b, ..., s^1_b, s^1_a, ..., s^W_a)
    i.e. bid levels ordered farthest-from-mid first (reversed), ask levels
    ordered closest-to-mid first (normal).

    With MBP-10 (10 levels, 0=best, 9=farthest):
        bid_vol_0 = bid_sz_09  (farthest bid)
        bid_vol_9 = bid_sz_00  (best bid)
        ask_vol_0 = ask_sz_00  (best ask)
        ask_vol_9 = ask_sz_09  (farthest ask)

    These are individual (non-cumulative) level sizes, stored RAW (no z-scoring).
    The DataLoader applies per-window max-scaling.
    """
    df = df.copy()
    for i in range(PRICE_LEVELS):
        df[f"bid_vol_{i}"] = df[f"bid_sz_{9 - i:02d}"].astype(float)
        df[f"ask_vol_{i}"] = df[f"ask_sz_{i:02d}"].astype(float)
    return df


def compute_all_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all raw feature computations in the correct order."""
    df = compute_mid_and_spread(df)
    df = compute_imbalances(df)
    df = compute_ofi(df)           # does its own reset_index
    df = compute_lob_features(df)
    df = compute_deepvol_features(df)
    return df


# ── Section 4: Label computation ──────────────────────────────────────────────

def compute_raw_returns(
    mid: pd.Series,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
) -> pd.DataFrame:
    """Smoothed forward mid-price returns using Paper 1's centered window.

    r_h[t] = (m̄_{t+h}(k) − mid[t]) / mid[t]

    m̄_{t+h}(k) = mean(mid[t+h−k .. t+h+k])   (2k+1 = 11 events, k=5)

    Implementation via cumsum trick (O(N) per horizon):
        sum(mid[t+h-k .. t+h+k])
            = cumsum[t+h+k] − cumsum[t+h-k-1]
            = cs.shift(-(h+k)) − cs.shift(-(h-k-1))

    Since all horizons h ≥ 10 > k = 5, h-k-1 ≥ 4 ≥ 0, so no negative shifts.

    NaN zone: last (h+k) rows per day have NaN (no complete forward window).
    """
    cs = mid.cumsum()
    result: dict[str, pd.Series] = {}
    for h in horizons:
        fwd_far  = cs.shift(-(h + k))      # cumsum[t+h+k]
        fwd_near = cs.shift(-(h - k - 1))  # cumsum[t+h-k-1]
        window_sum = fwd_far - fwd_near
        window_mean = window_sum / (2 * k + 1)
        result[f"ret_{h}"] = (window_mean - mid) / mid
    return pd.DataFrame(result, index=mid.index)


def compute_gamma_thresholds(
    gamma_accum: dict[str, dict[int, list[np.ndarray]]],
) -> dict[str, dict[int, float]]:
    """Compute symmetric γ threshold per symbol per horizon (Paper 1 formula).

    γ̂_h = (|Q̂_h(1/3)| + Q̂_h(2/3)) / 2

    Returns {symbol: {horizon: gamma_float}}.
    Labels: ret < −γ → 0 (down), ret > +γ → 2 (up), else → 1 (stationary).
    """
    thresholds: dict[str, dict[int, float]] = {}
    for symbol, by_h in gamma_accum.items():
        thresholds[symbol] = {}
        for h, arrays in by_h.items():
            all_ret = np.concatenate(arrays).astype(np.float32)
            q33 = float(np.percentile(all_ret, 100.0 / 3))
            q67 = float(np.percentile(all_ret, 200.0 / 3))
            thresholds[symbol][h] = (abs(q33) + q67) / 2.0
    return thresholds


def apply_labels(
    ret_df: pd.DataFrame,
    thresholds: dict[int, float],
) -> pd.DataFrame:
    """Apply symmetric γ thresholds to produce 3-class labels.

    Encoding: 0=down (ret < −γ), 1=stationary, 2=up (ret > +γ), −1=NaN.
    """
    label_df = pd.DataFrame(index=ret_df.index)
    for h, gamma in thresholds.items():
        ret = ret_df[f"ret_{h}"]
        label = np.where(
            ret.isna(), -1,
            np.where(ret < -gamma, 0,
            np.where(ret > gamma, 2, 1)),
        ).astype(np.int8)
        label_df[f"label_{h}"] = label
    return label_df


# ── Section 5: 5-day trailing normalization ────────────────────────────────────

def compute_day_feature_stats(
    sym_df: pd.DataFrame,
    raw_cols: list[str],
    inplace_cols: list[str],
) -> dict[str, tuple[float, float, int]]:
    """Compute (mean, std_pop, count) for each normalizable feature column.

    raw_cols    : LOB_RAW_COLS  — bid_px_raw_i, ask_px_raw_i, etc.
    inplace_cols: ZSCORE_INPLACE_COLS — bid_ofi_i, ask_ofi_i, mid, spread, imb_i
    """
    stats: dict[str, tuple[float, float, int]] = {}
    for col in raw_cols + inplace_cols:
        vals = sym_df[col].dropna().values.astype(np.float64)
        n = len(vals)
        if n == 0:
            stats[col] = (0.0, 1.0, 0)
        else:
            mu = float(vals.mean())
            sigma = float(vals.std(ddof=0))
            stats[col] = (mu, sigma, n)
    return stats


def compute_trailing_norm_stats(
    day_stats: dict[str, dict[str, dict[str, tuple[float, float, int]]]],
    all_dates: list[str],
    window: int = NORM_DAYS,
) -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    """For every (symbol, date), pool stats from the previous `window` trading days.

    Uses the standard pooled-variance formula for combining group statistics:
        N_total = Σ N_i
        μ_pooled = Σ (N_i · μ_i) / N_total
        σ²_pooled = Σ (N_i · (σ_i² + μ_i²)) / N_total − μ_pooled²

    Falls back to current day's stats when fewer than `window` preceding days exist.

    Returns {symbol: {date: {col: (mu, sigma)}}}
    """
    norm_stats: dict[str, dict[str, dict[str, tuple[float, float]]]] = defaultdict(dict)

    for symbol, by_date in day_stats.items():
        dates_for_sym = [d for d in all_dates if d in by_date]
        for date_str in dates_for_sym:
            idx = dates_for_sym.index(date_str)
            lookback = dates_for_sym[max(0, idx - window): idx]

            if not lookback:
                # No history yet: use current day's own stats
                norm_stats[symbol][date_str] = {
                    col: (mu, max(sigma, 1e-8))
                    for col, (mu, sigma, _) in by_date[date_str].items()
                }
                continue

            pooled: dict[str, tuple[float, float]] = {}
            for col in by_date[date_str]:
                groups = [by_date[d][col] for d in lookback if col in by_date.get(d, {})]
                if not groups:
                    mu0, sigma0, _ = by_date[date_str][col]
                    pooled[col] = (mu0, max(sigma0, 1e-8))
                    continue

                N_total = sum(g[2] for g in groups)
                if N_total == 0:
                    mu0, sigma0, _ = by_date[date_str][col]
                    pooled[col] = (mu0, max(sigma0, 1e-8))
                    continue

                mu_p = sum(g[0] * g[2] for g in groups) / N_total
                var_p = (
                    sum(g[2] * (g[1] ** 2 + g[0] ** 2) for g in groups) / N_total
                    - mu_p ** 2
                )
                sigma_p = math.sqrt(max(var_p, 0.0))
                pooled[col] = (mu_p, max(sigma_p, 1e-8))

            norm_stats[symbol][date_str] = pooled

    return dict(norm_stats)


def normalize_features(
    sym_df: pd.DataFrame,
    norm: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Apply z-score normalization using pre-computed (mu, sigma) per column.

    LOB raw cols (bid_px_raw_i → bid_px_z_i): rename after normalizing.
    OF + shared cols (bid_ofi_i, imb_i, mid, spread): normalized in-place.
    deepVOL cols (bid_vcum_i, ask_vcum_i): left untouched (raw).
    """
    df = sym_df.copy()

    # Normalize and rename deepLOB raw → z-scored columns
    for raw_col, z_col in zip(LOB_RAW_COLS, LOB_ZSCORE_COLS):
        if raw_col in norm and raw_col in df.columns:
            mu, sigma = norm[raw_col]
            df[z_col] = ((df[raw_col] - mu) / sigma).astype(np.float32)

    # Normalize in-place: deepOF + shared
    for col in ZSCORE_INPLACE_COLS:
        if col in norm and col in df.columns:
            mu, sigma = norm[col]
            df[col] = ((df[col] - mu) / sigma).astype(np.float32)

    return df


# ── Section 6: Orchestration ───────────────────────────────────────────────────

def run_stats_and_gamma_pass(
    day_entries: list[tuple[str, list[Path]]],
    date_to_split: dict[str, str],
    gamma_subsample: int = 100,
) -> tuple[
    dict[str, dict[str, dict[str, tuple[float, float, int]]]],
    dict[str, dict[int, list[np.ndarray]]],
]:
    """Pass 1: load every day, compute raw features, record per-day stats and
    accumulate subsampled returns (training days only) for gamma computation.

    Returns
    -------
    day_stats   : {symbol: {date: {col: (mean, std_pop, count)}}}
    gamma_accum : {symbol: {horizon: [arrays...]}}
    """
    day_stats: dict[str, dict[str, dict[str, tuple[float, float, int]]]] = defaultdict(dict)
    gamma_accum: dict[str, dict[int, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    n = len(day_entries)

    for idx, (date_str, paths) in enumerate(day_entries):
        split = date_to_split[date_str]
        print(f"  [pass 1] {idx+1}/{n}  {date_str}  ({split})", flush=True)
        df = load_session_df(paths)

        for symbol in df["symbol"].dropna().unique():
            sym_df = df[df["symbol"] == symbol].copy().reset_index(drop=True)
            sym_df = compute_all_raw_features(sym_df)

            # Record per-day feature statistics for normalization
            day_stats[symbol][date_str] = compute_day_feature_stats(
                sym_df, LOB_RAW_COLS, ZSCORE_INPLACE_COLS
            )

            # Accumulate returns on training days only
            if split == "train":
                mid = sym_df["mid"].reset_index(drop=True)
                ret_df = compute_raw_returns(mid, HORIZONS)
                for h in HORIZONS:
                    valid = ret_df[f"ret_{h}"].dropna().values.astype(np.float32)
                    if len(valid):
                        gamma_accum[symbol][h].append(valid[::gamma_subsample])

        del df

    return dict(day_stats), dict(gamma_accum)


def run_feature_pass(
    day_entries: list[tuple[str, list[Path]]],
    date_to_split: dict[str, str],
    gamma_thresholds: dict[str, dict[int, float]],
    norm_stats: dict[str, dict[str, dict[str, tuple[float, float]]]],
    output_dir: Path,
) -> dict[str, dict[str, int]]:
    """Pass 2: normalize, label, write Parquet per symbol.

    Uses pyarrow.parquet.ParquetWriter for incremental row-group writes
    (one row-group per day) to avoid holding all days in RAM.
    """
    writers: dict[str, pq.ParquetWriter] = {}
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n = len(day_entries)

    try:
        for idx, (date_str, paths) in enumerate(day_entries):
            split = date_to_split[date_str]
            print(f"  [pass 2] {idx+1}/{n}  {date_str}  ({split})", flush=True)
            df = load_session_df(paths)

            for symbol in df["symbol"].dropna().unique():
                if symbol not in gamma_thresholds:
                    continue

                sym_df = df[df["symbol"] == symbol].copy().reset_index(drop=True)
                sym_df = compute_all_raw_features(sym_df)

                # 5-day z-score normalization
                day_norm = norm_stats.get(symbol, {}).get(date_str, {})
                sym_df = normalize_features(sym_df, day_norm)

                # Labels
                mid = sym_df["mid"]   # already normalized
                mid_raw = (sym_df["bid_px_00"] + sym_df["ask_px_00"]) / 2.0
                ret_df = compute_raw_returns(mid_raw, HORIZONS)   # returns from raw mid
                label_df = apply_labels(ret_df, gamma_thresholds[symbol])

                # ── assemble output ────────────────────────────────────────
                out: dict[str, Any] = {}
                out["ts_event"] = sym_df["ts_event"].values
                out["mid_raw"] = mid_raw.values.astype(np.float64)

                for col in LOB_ZSCORE_COLS:
                    out[col] = sym_df[col].values.astype(np.float32)
                for col in OF_COLS:
                    out[col] = sym_df[col].values.astype(np.float32)
                for col in DEEPVOL_COLS:
                    out[col] = sym_df[col].values.astype(np.float32)
                for col in SHARED_COLS:
                    out[col] = sym_df[col].values.astype(np.float32)
                for h in HORIZONS:
                    out[f"ret_{h}"] = ret_df[f"ret_{h}"].values.astype(np.float32)
                    out[f"label_{h}"] = label_df[f"label_{h}"].values
                out["split"] = np.full(len(sym_df), split, dtype=object)
                out["date"] = np.full(len(sym_df), date_str, dtype=object)

                out_df = pd.DataFrame(out)

                # ── write row-group ────────────────────────────────────────
                sym_out = output_dir / symbol
                sym_out.mkdir(parents=True, exist_ok=True)
                parquet_path = sym_out / "features_labels.parquet"

                table = pa.Table.from_pandas(out_df, preserve_index=False)
                if symbol not in writers:
                    writers[symbol] = pq.ParquetWriter(
                        str(parquet_path), table.schema, compression="snappy"
                    )
                writers[symbol].write_table(table)
                split_counts[symbol][split] += len(out_df)

            del df

    finally:
        for w in writers.values():
            w.close()

    return dict(split_counts)


# ── Section 7: Entry point ─────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dirs", nargs="+", type=Path, required=True, metavar="DIR",
        help="Directories containing xnas-itch-YYYYMMDD.mbp-10.dbn files.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, metavar="DIR",
        help="Root output directory; {SYMBOL}/ subdirs are created automatically.",
    )
    parser.add_argument(
        "--max-days", type=int, default=None, metavar="N",
        help="Limit to the first N trading days (dry-run / test mode).",
    )
    parser.add_argument(
        "--symbols", nargs="+", default=None, metavar="SYM",
        help="Restrict to specific symbols (default: all discovered).",
    )
    parser.add_argument(
        "--gamma-subsample", type=int, default=100, metavar="N",
        help="Use every N-th return for quantile estimation (default: 100).",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Reprocess even if output Parquet already exists.",
    )
    args = parser.parse_args()

    for d in args.input_dirs:
        if not d.is_dir():
            print(f"ERROR: input directory not found: {d}", file=sys.stderr)
            sys.exit(2)

    day_entries = discover_dbn_files(args.input_dirs)
    if not day_entries:
        print("ERROR: no .dbn files found.", file=sys.stderr)
        sys.exit(2)
    if args.max_days is not None:
        day_entries = day_entries[: args.max_days]

    date_to_split = assign_splits(day_entries)
    all_dates = [d for d, _ in day_entries]
    n_train = sum(1 for s in date_to_split.values() if s == "train")
    n_val   = sum(1 for s in date_to_split.values() if s == "val")
    n_test  = sum(1 for s in date_to_split.values() if s == "test")
    print(f"Found {len(day_entries)} trading days.")
    print(f"Split: {n_train} train / {n_val} val / {n_test} test.")

    # ── Pass 1: day stats + gamma accumulation ─────────────────────────────
    print("\n=== Pass 1: computing per-day stats and γ accumulators ===")
    day_stats, gamma_accum = run_stats_and_gamma_pass(
        day_entries, date_to_split, args.gamma_subsample
    )

    # ── In-memory: compute gamma and trailing norm stats ───────────────────
    # Filter to requested symbols before gamma computation
    if args.symbols:
        gamma_accum = {s: v for s, v in gamma_accum.items() if s in args.symbols}
        day_stats   = {s: v for s, v in day_stats.items()   if s in args.symbols}

    if not gamma_accum:
        print("ERROR: no training data found for requested symbols.", file=sys.stderr)
        sys.exit(2)

    gamma_thresholds = compute_gamma_thresholds(gamma_accum)
    del gamma_accum

    norm_stats = compute_trailing_norm_stats(day_stats, all_dates, window=NORM_DAYS)
    del day_stats

    print(f"Symbols ready: {sorted(gamma_thresholds.keys())}")

    # ── Skip cached symbols ────────────────────────────────────────────────
    if not args.no_cache:
        to_process = {}
        for sym, thresh in gamma_thresholds.items():
            p = args.output_dir / sym / "features_labels.parquet"
            if p.exists():
                print(f"  Skipping {sym}: already exists. Use --no-cache to reprocess.")
            else:
                to_process[sym] = thresh
        gamma_thresholds = to_process

    if not gamma_thresholds:
        print("All symbols already processed. Done.")
        return

    # ── Pass 2: features + labels + write ──────────────────────────────────
    print("\n=== Pass 2: normalizing, labeling, writing Parquet ===")
    split_counts = run_feature_pass(
        day_entries, date_to_split, gamma_thresholds, norm_stats, args.output_dir
    )

    # ── Write stats.json ───────────────────────────────────────────────────
    from datetime import date as _date
    today = _date.today().isoformat()

    for symbol, counts in split_counts.items():
        stats: dict[str, Any] = {
            "symbol": symbol,
            "total_rows": sum(counts.values()),
            "split_counts": dict(counts),
            "gamma_thresholds": {str(h): g for h, g in gamma_thresholds[symbol].items()},
            "lob_zscore_cols": LOB_ZSCORE_COLS,
            "of_cols": OF_COLS,
            "deepvol_cols": DEEPVOL_COLS,
            "shared_cols": SHARED_COLS,
            "label_cols": [f"label_{h}" for h in HORIZONS],
            "return_cols": [f"ret_{h}" for h in HORIZONS],
            "horizons": HORIZONS,
            "smooth_k": SMOOTH_K,
            "norm_days": NORM_DAYS,
            "gamma_subsample": args.gamma_subsample,
            "processing_date": today,
        }
        stats_path = args.output_dir / symbol / "stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  {symbol}: {sum(counts.values()):,} rows  →  {stats_path.parent}/")

    print("\nDone.")


if __name__ == "__main__":
    main()
