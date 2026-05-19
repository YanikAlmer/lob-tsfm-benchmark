#!/usr/bin/env python3
"""
run_tsfm.py — Zero-shot TSFM inference on LOB data.

Evaluates Chronos, TimesFM, Moirai-2, Toto, Lag-Llama, Sundial, FinCast, and
FlowState on limit order book price direction prediction. Reads from the
processed Parquet output of process_lob.py; no new raw data processing is needed.

Nine input signals are tested per model (data representation experiment):
  mid          — raw mid-price (mid_raw column from Parquet)
  ret          — log-returns of mid-price (stationary; 0.0 at day boundaries)
  mid_z        — rolling z-scored mid-price (mid column from Parquet)
  spread       — rolling z-scored bid-ask spread
  ofi          — net order flow: sum(bid_ofi_i) − sum(ask_ofi_i)  [z-scored, all levels]
  ofi_0        — top-of-book net order flow: bid_ofi_0 − ask_ofi_0  [z-scored]
  imb          — book imbalance: (Σbid_vol − Σask_vol) / (Σbid_vol + Σask_vol)  [all levels]
  imb_0        — top-of-book imbalance: (bid_vol_9 − ask_vol_0) / (bid_vol_9 + ask_vol_0)
  price_impact — net OFI × z-scored spread  (flow × liquidity composite)

Each TSFM predicts the signal 1005 steps ahead (max_horizon + smooth_k).
For the mid signal, predictions are converted to returns using mid-price
gamma thresholds from stats.json. For ofi/imb, signal-domain thresholds
are calibrated from the training set using the same symmetric formula.

Output: results/tsfm/{model}/{signal}/{symbol}/predictions.parquet

Usage (from project root, using the Python 3.11 venv):
  .venv311/bin/python scripts/run_tsfm.py \\
    --processed-dir "/Volumes/Mom Drive/Bachelor-Thesis/processed" \\
    --output-dir    "results/tsfm" \\
    --models        chronos2 timesfm moirai2 \\
    --signals       mid ofi imb \\
    --symbols       NVDA AMZN ARM DDOG TEAM SNPS \\
    --context-lens  512 \\
    --stride        500 \\
  --batch-size    128 \\
  --num-samples   20 \\
  --sundial-micro-batch 8 \\
  --toto-micro-batch    8 \\
  --chronos-model amazon/chronos-t5-tiny \\
  --device        cuda \\
  --keep-last-days 60

Large symbols (AMZN/NVDA): data loads via streaming skeleton + per-signal column reads
(no full-DataFrame pq.read_table) so Colab RAM stays bounded; use --keep-last-days to
restrict history when needed.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import subprocess
import time
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Constants ──────────────────────────────────────────────────────────────────

HORIZONS: list[int] = [10, 20, 50, 100, 1000]
SMOOTH_K: int = 5
MAX_HORIZON: int = max(HORIZONS)
PRED_LEN: int = MAX_HORIZON + SMOOTH_K   # 1005 — covers all horizons + smoothing window
PRICE_LEVELS: int = 10
SEED: int = 42

SignalType = Literal["mid", "ret", "mid_z", "spread", "ofi", "ofi_0", "imb", "imb_0", "price_impact"]

# Compact split encoding for skeleton arrays (saves RAM vs per-row Python strings)
SPLIT_TRAIN: np.uint8 = np.uint8(0)
SPLIT_VAL: np.uint8 = np.uint8(1)
SPLIT_TEST: np.uint8 = np.uint8(2)

# Models whose adapter must be reinstantiated when context length changes
CONTEXT_DEPENDENT_MODELS: frozenset[str] = frozenset({"timesfm", "moirai2", "lagllama", "fincast"})

# Subset of features_labels.parquet columns (see process_lob.py). Omits deepLOB z-score
# price/size grids (40 cols), per-level imb_* (10), and ret_* (5) — not used here —
# to reduce RAM when loading multi-symbol / long-history Parquet on Colab.
RUN_TSFM_PARQUET_COLUMNS: tuple[str, ...] = (
    "ts_event",
    "date",
    "split",
    "mid_raw",
    "mid",
    "spread",
    *(f"label_{h}" for h in HORIZONS),
    *(f"bid_ofi_{i}" for i in range(PRICE_LEVELS)),
    *(f"ask_ofi_{i}" for i in range(PRICE_LEVELS)),
    *(f"bid_vol_{i}" for i in range(PRICE_LEVELS)),
    *(f"ask_vol_{i}" for i in range(PRICE_LEVELS)),
)

# Streaming loader: only these columns are materialized as the per-symbol skeleton (~few GiB).
SKELETON_COLUMNS: tuple[str, ...] = (
    "ts_event",
    "date",
    "split",
    "mid_raw",
    *(f"label_{h}" for h in HORIZONS),
)

STREAM_BATCH_ROWS: int = 1_000_000

_SPLIT_STR_TO_CODE: dict[str, int] = {"train": 0, "val": 1, "test": 2}

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        s = r.stdout.strip()
        return s or None
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _hf_revision(model_id: str | None) -> str | None:
    if not model_id or "/" not in str(model_id):
        return None
    if str(model_id).startswith("naive/"):
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id).sha  # type: ignore[no-any-return]
    except Exception:
        return None


def _torch_dtype_str(torch_dtype: Any) -> str:
    if torch_dtype is None:
        return "default"
    s = str(torch_dtype)
    return s.replace("torch.", "")


def _cuda_device_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except ImportError:
        pass
    return None


def _collect_package_versions() -> dict[str, str | None]:
    names = (
        "chronos-forecasting",
        "timesfm",
        "uni2ts",
        "toto-ts",
        "lag-llama",
        "transformers",
        "torch",
    )
    return {n: _pkg_version(n) for n in names}


def _adapter_tsfm_identity(adapter: Any) -> dict[str, Any]:
    """Fields from a TSFM adapter for provenance JSON."""
    out: dict[str, Any] = {
        "model_id": getattr(adapter, "model_id", None),
        "model_revision": getattr(adapter, "model_revision", None),
        "model_variant": getattr(adapter, "model_variant", None),
    }
    ckpt = getattr(adapter, "ckpt_path", None)
    if ckpt is not None:
        out["ckpt_path"] = str(ckpt)
    fc = getattr(adapter, "forecast_config", None)
    if fc is not None:
        out["timesfm_forecast_config"] = fc
    return out


def build_run_metadata(
    *,
    adapter: Any,
    model_name: str,
    signal_type: SignalType,
    symbol: str,
    context_len: int,
    pred_len: int,
    smooth_k: int,
    stride: int,
    horizons: list[int],
    thresholds: dict[int, float],
    threshold_source: str,
    num_samples: int,
    torch_dtype_str: str,
    batch_size: int,
    device: str,
    keep_last_days: int | None,
    processed_dir: Path,
    seed: int,
    produces_samples: bool = False,
) -> dict[str, Any]:
    ident = _adapter_tsfm_identity(adapter)
    gamma_thresholds = {str(h): float(thresholds[h]) for h in sorted(thresholds.keys())}
    if produces_samples:
        proba_meta = {
            "source": "per_sample_class_fraction",
            "smoothing": "laplace",
            "alpha": float(PROBA_SMOOTHING_ALPHA),
            "n_samples": int(num_samples),
        }
    else:
        proba_meta = {"source": "none", "smoothing": "none"}
    return {
        "schema_version": "2",
        "model_name": model_name,
        **ident,
        "signal": signal_type,
        "symbol": symbol,
        "context_len": int(context_len),
        "pred_len": int(pred_len),
        "smooth_k": int(smooth_k),
        "stride": int(stride),
        "horizons": list(horizons),
        "num_samples": int(num_samples),
        "torch_dtype": torch_dtype_str,
        "batch_size": int(batch_size),
        "device": str(device),
        "keep_last_days": keep_last_days,
        "gamma_thresholds": gamma_thresholds,
        "threshold_source": threshold_source,
        "produces_samples": bool(produces_samples),
        "pred_proba": proba_meta,
        "python_version": platform.python_version(),
        "package_versions": _collect_package_versions(),
        "cuda_device_name": _cuda_device_name(),
        "seed": int(seed),
        "git_commit": _git_commit(),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "processed_dir": str(processed_dir.resolve()),
    }


def _compact_tsfm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast floats to float32 and labels to int8 to cut RAM (Colab-safe)."""
    for c in df.columns:
        if c == "ts_event":
            continue
        s = df[c]
        if pd.api.types.is_float_dtype(s.dtype):
            df[c] = s.astype(np.float32)
    for h in HORIZONS:
        col = f"label_{h}"
        if col in df.columns:
            df[col] = df[col].astype(np.int8)
    return df


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── Section 1: Data loading and signal construction ────────────────────────────

def load_symbol_data(
    processed_dir: Path,
    symbol: str,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Load processed Parquet and gamma thresholds for a symbol."""
    parquet_path = processed_dir / symbol / "features_labels.parquet"
    stats_path   = processed_dir / symbol / "stats.json"

    print(f"  Reading {parquet_path} (subset of columns for lower RAM) ...", flush=True)
    cols = list(RUN_TSFM_PARQUET_COLUMNS)
    try:
        # PyArrow → pandas often uses less peak RAM than pd.read_parquet alone.
        # memory_map can reduce peak RAM for large local files (Colab: stage to /content first).
        table = pq.read_table(str(parquet_path), columns=cols, memory_map=True)
        df = table.to_pandas()
    except Exception as e:
        print(f"  PyArrow read failed ({e}); trying pandas with column subset...", flush=True)
        try:
            df = pd.read_parquet(parquet_path, columns=cols)
        except Exception as e2:
            print(f"  Column-pruned read failed ({e2}); falling back to full file.", flush=True)
            df = pd.read_parquet(parquet_path)

    df = _compact_tsfm_frame(df)
    gc.collect()
    mem = int(df.memory_usage(deep=True).sum())
    print(f"  Loaded {len(df):,} rows (~{mem / 1e9:.2f} GiB dataframe, deep estimate)", flush=True)

    with open(stats_path) as f:
        stats = json.load(f)

    gamma_thresholds: dict[int, float] = {
        int(k): float(v) for k, v in stats["gamma_thresholds"].items()
    }
    return df, gamma_thresholds


def build_signal(df: pd.DataFrame, signal_type: SignalType) -> np.ndarray:
    """Compute the univariate input signal from the Parquet columns.

    mid:          raw mid-price (USD)
    ret:          log-returns of mid-price; 0.0 at day boundaries (stationary)
    mid_z:        rolling z-scored mid-price (from 'mid' column)
    spread:       rolling z-scored bid-ask spread
    ofi:          net order flow = sum_i(bid_ofi_i) - sum_i(ask_ofi_i)  [z-scored, all levels]
    ofi_0:        top-of-book net OFI = bid_ofi_0 - ask_ofi_0  [z-scored]
    imb:          book imbalance = (Σbid_vol - Σask_vol) / (Σbid_vol + Σask_vol)  in [-1, 1]
    imb_0:        top-of-book imbalance using best bid (bid_vol_9) and best ask (ask_vol_0)
                  Note: bid_vol uses reversed indexing — bid_vol_9 = bid_sz_00 (best bid)
    price_impact: net OFI (z-scored) × z-scored spread  (flow × liquidity composite)
    """
    if signal_type == "mid":
        return df["mid_raw"].values.astype(np.float32)

    if signal_type == "ret":
        log_mid = np.log(df["mid_raw"].values.astype(np.float64))
        ret = np.diff(log_mid, prepend=log_mid[0])  # ret[0] = 0.0
        days = df["date"].astype(str).values
        boundaries = np.where(days[1:] != days[:-1])[0] + 1
        ret[boundaries] = 0.0
        return ret.astype(np.float32)

    if signal_type == "mid_z":
        return df["mid"].values.astype(np.float32)

    if signal_type == "spread":
        return df["spread"].values.astype(np.float32)

    if signal_type == "ofi":
        bid = df[[f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        ask = df[[f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        return (bid - ask).astype(np.float32)

    if signal_type == "ofi_0":
        return (df["bid_ofi_0"] - df["ask_ofi_0"]).values.astype(np.float32)

    if signal_type == "imb":
        bid = df[[f"bid_vol_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        ask = df[[f"ask_vol_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        total = bid + ask
        return np.where(total > 0, (bid - ask) / total, 0.0).astype(np.float32)

    if signal_type == "imb_0":
        # bid_vol uses reversed indexing: bid_vol_9 = bid_sz_00 (best bid)
        # ask_vol uses normal indexing:   ask_vol_0 = ask_sz_00 (best ask)
        bid = df["bid_vol_9"].values.astype(np.float64)
        ask = df["ask_vol_0"].values.astype(np.float64)
        total = bid + ask
        return np.where(total > 0, (bid - ask) / total, 0.0).astype(np.float32)

    if signal_type == "price_impact":
        bid = df[[f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        ask = df[[f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]].sum(axis=1).values
        ofi_net = (bid - ask).astype(np.float32)
        spread_z = df["spread"].values.astype(np.float32)
        return ofi_net * spread_z

    raise ValueError(f"Unknown signal type: {signal_type}")


# ── Streaming skeleton + per-signal Parquet reads (Colab / large symbols) ─────

@dataclass
class SymbolSkeleton:
    """Minimal per-symbol arrays kept in RAM for all signals (no full DataFrame)."""

    ts_event: np.ndarray       # datetime64[ns]
    date: np.ndarray           # int32 YYYYMMDD (matches pandas day-boundary semantics for ret)
    split: np.ndarray          # uint8: SPLIT_TRAIN / SPLIT_VAL / SPLIT_TEST
    mid_raw: np.ndarray        # float64 (matches run_experiment)
    labels: np.ndarray         # [N, len(HORIZONS)] int8
    n_rows: int
    parquet_path: Path
    parquet_num_rows: int      # row count in file (for streaming alignment + optional mask)
    row_mask_full_file: np.ndarray | None = None  # bool mask len parquet_num_rows if --keep-last-days


def _encode_split_batch(values: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=np.uint8)
    for i, x in enumerate(np.asarray(values)):
        key = str(x).lower()
        out[i] = np.uint8(_SPLIT_STR_TO_CODE.get(key, 0))
    return out


def _ts_event_to_numpy64(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    arr = col.cast(pa.timestamp("ns"))
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype="datetime64[ns]")


def _date_column_to_yyyymmdd_int32(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Match pandas day boundaries used by build_signal (date column as YYYYMMDD int)."""
    raw = col.to_numpy(zero_copy_only=False)
    s = pd.to_datetime(pd.Series(raw), errors="coerce")
    y = s.dt.year.to_numpy(dtype=np.int64)
    m = s.dt.month.to_numpy(dtype=np.int64)
    d = s.dt.day.to_numpy(dtype=np.int64)
    return (y * 10000 + m * 100 + d).astype(np.int32)


def _skeleton_mem_bytes(skel: SymbolSkeleton) -> int:
    return (
        skel.ts_event.nbytes
        + skel.date.nbytes
        + skel.split.nbytes
        + skel.mid_raw.nbytes
        + skel.labels.nbytes
    )


def _mask_last_n_trading_days(date_arr: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask: True for rows whose calendar day is in the last `n` unique days."""
    uniq = np.unique(date_arr)
    if len(uniq) <= n:
        return np.ones(len(date_arr), dtype=bool)
    keep = uniq[-n:]
    return np.isin(date_arr, keep)


def mask_skeleton(skeleton: SymbolSkeleton, row_mask: np.ndarray) -> SymbolSkeleton:
    """Slice skeleton arrays (used after --keep-last-days)."""
    return SymbolSkeleton(
        ts_event=skeleton.ts_event[row_mask],
        date=skeleton.date[row_mask],
        split=skeleton.split[row_mask],
        mid_raw=skeleton.mid_raw[row_mask],
        labels=skeleton.labels[row_mask],
        n_rows=int(row_mask.sum()),
        parquet_path=skeleton.parquet_path,
        parquet_num_rows=skeleton.parquet_num_rows,
        row_mask_full_file=skeleton.row_mask_full_file,
    )


def load_skeleton(
    processed_dir: Path,
    symbol: str,
    keep_last_days: int | None = None,
) -> tuple[SymbolSkeleton, dict[int, float]]:
    """Stream skeleton columns from Parquet into numpy (no full-DataFrame materialization)."""
    parquet_path = processed_dir / symbol / "features_labels.parquet"
    stats_path = processed_dir / symbol / "stats.json"

    print(f"  Reading skeleton from {parquet_path} (streaming columns)...", flush=True)
    pf = pq.ParquetFile(str(parquet_path), memory_map=True)
    n_total = int(pf.metadata.num_rows)

    ts_event = np.empty(n_total, dtype="datetime64[ns]")
    date = np.empty(n_total, dtype=np.int32)
    split = np.empty(n_total, dtype=np.uint8)
    mid_raw = np.empty(n_total, dtype=np.float64)
    labels = np.empty((n_total, len(HORIZONS)), dtype=np.int8)

    offset = 0
    cols = list(SKELETON_COLUMNS)
    for batch in pf.iter_batches(batch_size=STREAM_BATCH_ROWS, columns=cols):
        n = batch.num_rows
        sl = slice(offset, offset + n)
        ts_event[sl] = _ts_event_to_numpy64(batch.column("ts_event"))
        date[sl] = _date_column_to_yyyymmdd_int32(batch.column("date"))
        split[sl] = _encode_split_batch(batch.column("split").to_numpy(zero_copy_only=False))
        mid_raw[sl] = np.asarray(
            batch.column("mid_raw").to_numpy(zero_copy_only=False), dtype=np.float64
        )
        for j, h in enumerate(HORIZONS):
            labels[sl, j] = np.asarray(
                batch.column(f"label_{h}").to_numpy(zero_copy_only=False), dtype=np.int8
            )
        offset += n

    if offset != n_total:
        raise RuntimeError(f"Skeleton row count mismatch: expected {n_total}, got {offset}")

    with open(stats_path) as f:
        stats = json.load(f)
    gamma_thresholds: dict[int, float] = {
        int(k): float(v) for k, v in stats["gamma_thresholds"].items()
    }

    skeleton = SymbolSkeleton(
        ts_event=ts_event,
        date=date,
        split=split,
        mid_raw=mid_raw,
        labels=labels,
        n_rows=n_total,
        parquet_path=parquet_path,
        parquet_num_rows=n_total,
        row_mask_full_file=None,
    )

    if keep_last_days is not None and keep_last_days > 0:
        m = _mask_last_n_trading_days(skeleton.date, keep_last_days)
        n_keep = int(m.sum())
        print(
            f"  --keep-last-days={keep_last_days}: keeping {n_keep:,} / {n_total:,} rows",
            flush=True,
        )
        skeleton = replace(skeleton, row_mask_full_file=m)
        skeleton = mask_skeleton(skeleton, m)
        gc.collect()

    mem = _skeleton_mem_bytes(skeleton)
    print(
        f"  Loaded skeleton: {skeleton.n_rows:,} rows (~{mem / 1e9:.2f} GiB arrays)",
        flush=True,
    )
    return skeleton, gamma_thresholds


def _signal_columns_for_type(signal_type: SignalType) -> list[str]:
    if signal_type == "mid_z":
        return ["mid"]
    if signal_type == "spread":
        return ["spread"]
    if signal_type == "ofi_0":
        return ["bid_ofi_0", "ask_ofi_0"]
    if signal_type == "imb_0":
        return ["bid_vol_9", "ask_vol_0"]
    if signal_type == "ofi":
        return [f"bid_ofi_{i}" for i in range(PRICE_LEVELS)] + [f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]
    if signal_type == "imb":
        return [f"bid_vol_{i}" for i in range(PRICE_LEVELS)] + [f"ask_vol_{i}" for i in range(PRICE_LEVELS)]
    if signal_type == "price_impact":
        return _signal_columns_for_type("ofi") + ["spread"]
    raise ValueError(f"stream_signal_from_parquet: unsupported signal_type {signal_type}")


def _compute_signal_chunk(
    d: dict[str, np.ndarray],
    signal_type: SignalType,
) -> np.ndarray:
    """Vectorized signal from a batch dict (column name -> 1d numpy)."""
    if signal_type == "mid_z":
        return d["mid"].astype(np.float32, copy=False)
    if signal_type == "spread":
        return d["spread"].astype(np.float32, copy=False)
    if signal_type == "ofi_0":
        return (d["bid_ofi_0"] - d["ask_ofi_0"]).astype(np.float32, copy=False)
    if signal_type == "imb_0":
        bid = d["bid_vol_9"].astype(np.float64, copy=False)
        ask = d["ask_vol_0"].astype(np.float64, copy=False)
        total = bid + ask
        return np.where(total > 0, (bid - ask) / total, 0.0).astype(np.float32)
    if signal_type == "ofi":
        # Match pandas .sum(axis=1) in float64 before astype(float32)
        bid = np.stack(
            [d[f"bid_ofi_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        ask = np.stack(
            [d[f"ask_ofi_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        return (bid - ask).astype(np.float32, copy=False)
    if signal_type == "imb":
        bid = np.stack(
            [d[f"bid_vol_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        ask = np.stack(
            [d[f"ask_vol_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        total = bid + ask
        return np.where(total > 0, (bid - ask) / total, 0.0).astype(np.float32, copy=False)
    if signal_type == "price_impact":
        bid = np.stack(
            [d[f"bid_ofi_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        ask = np.stack(
            [d[f"ask_ofi_{i}"].astype(np.float64, copy=False) for i in range(PRICE_LEVELS)], axis=1
        ).sum(axis=1)
        ofi_net = (bid - ask).astype(np.float32, copy=False)
        spread_z = d["spread"].astype(np.float32, copy=False)
        return ofi_net * spread_z
    raise ValueError(f"_compute_signal_chunk: bad signal_type {signal_type}")


def _record_batch_to_float_dict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
    """Decode RecordBatch columns to numpy float arrays (float32 where possible)."""
    out: dict[str, np.ndarray] = {}
    for i in range(batch.num_columns):
        name = batch.schema.field(i).name
        col = batch.column(i)
        arr = col.to_numpy(zero_copy_only=False)
        if arr is None:
            arr = col.cast(pa.float64()).to_numpy(zero_copy_only=False)
        out[name] = np.asarray(arr, dtype=np.float32 if arr.dtype.kind == "f" else np.float64)
    return out


def stream_signal_from_parquet(
    parquet_path: Path,
    signal_type: SignalType,
    parquet_num_rows: int,
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Stream minimal columns and build one float32 signal vector (length n_rows or len(mask))."""
    if signal_type in ("mid", "ret"):
        raise ValueError("mid/ret are built from SymbolSkeleton, not Parquet stream")

    cols = _signal_columns_for_type(signal_type)
    pf = pq.ParquetFile(str(parquet_path), memory_map=True)

    if row_mask is None:
        out = np.empty(parquet_num_rows, dtype=np.float32)
        offset = 0
        for batch in pf.iter_batches(batch_size=STREAM_BATCH_ROWS, columns=cols):
            n = batch.num_rows
            d = _record_batch_to_float_dict(batch)
            out[offset : offset + n] = _compute_signal_chunk(d, signal_type)
            offset += n
        if offset != parquet_num_rows:
            raise RuntimeError(f"stream_signal: row count mismatch {offset} vs {parquet_num_rows}")
        mem = out.nbytes
        print(f"  Streamed signal '{signal_type}' (~{mem / 1e9:.2f} GiB float32)", flush=True)
        return out

    # Filtered: keep only rows where row_mask is True (mask length == full file)
    if len(row_mask) != parquet_num_rows:
        raise ValueError("row_mask length must match parquet_num_rows")
    chunks: list[np.ndarray] = []
    offset = 0
    for batch in pf.iter_batches(batch_size=STREAM_BATCH_ROWS, columns=cols):
        n = batch.num_rows
        m = row_mask[offset : offset + n]
        d = _record_batch_to_float_dict(batch)
        sig = _compute_signal_chunk(d, signal_type)
        if m.any():
            chunks.append(sig[m])
        offset += n
    if offset != parquet_num_rows:
        raise RuntimeError(f"stream_signal (masked): row count mismatch {offset} vs {parquet_num_rows}")
    out = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    mem = out.nbytes
    print(f"  Streamed signal '{signal_type}' (masked, ~{mem / 1e9:.2f} GiB float32)", flush=True)
    return out


def signal_from_skeleton(skeleton: SymbolSkeleton, signal_type: SignalType) -> np.ndarray:
    """mid / ret from skeleton only (no extra Parquet read)."""
    if signal_type == "mid":
        return skeleton.mid_raw.astype(np.float32, copy=False)
    if signal_type == "ret":
        log_mid = np.log(skeleton.mid_raw.astype(np.float64, copy=False))
        ret = np.diff(log_mid, prepend=log_mid[0])
        days = skeleton.date  # int32 YYYYMMDD — same adjacency as pandas date.astype(str)
        boundaries = np.where(days[1:] != days[:-1])[0] + 1
        ret[boundaries] = 0.0
        return ret.astype(np.float32, copy=False)
    raise ValueError(f"signal_from_skeleton: expected mid or ret, got {signal_type}")


def load_signal_array(skeleton: SymbolSkeleton, signal_type: SignalType) -> np.ndarray:
    """Build the full input signal for one experiment (skeleton + optional Parquet stream)."""
    if signal_type in ("mid", "ret"):
        return signal_from_skeleton(skeleton, signal_type)
    return stream_signal_from_parquet(
        skeleton.parquet_path,
        signal_type,
        skeleton.parquet_num_rows,
        row_mask=skeleton.row_mask_full_file,
    )


# ── Section 2: Threshold calibration (ofi / imb signals) ──────────────────────

def calibrate_signal_thresholds(
    signal: np.ndarray,
    split_arr: np.ndarray,
    date_arr: np.ndarray,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
    subsample: int = 100,
) -> dict[int, float]:
    """Compute signal-domain thresholds from training data.

    For each horizon h, the smoothed signal change at t+h is:
        Δ_h[t] = mean(signal[t+h-k .. t+h+k]) − signal[t]

    Threshold γ_h = (|Q(1/3)| + Q(2/3)) / 2  (same formula as mid-price gamma).

    Used for all non-mid signals; mid signal uses gamma_thresholds from stats.json.
    """
    thresholds: dict[int, float] = {}

    # Process per-day to avoid crossing day boundaries
    all_changes: dict[int, list[np.ndarray]] = {h: [] for h in horizons}

    for date in np.unique(date_arr):
        day_mask = (date_arr == date) & (split_arr == SPLIT_TRAIN)
        if not day_mask.any():
            continue
        day_idx = np.where(day_mask)[0]
        if len(day_idx) < MAX_HORIZON + k + 1:
            continue

        day_signal = signal[day_idx]
        day_cs = np.cumsum(day_signal.astype(np.float64))

        for h in horizons:
            # Valid local indices: k <= t and t+h+k < len(day_signal)
            n = len(day_signal)
            valid_t = np.arange(k, n - h - k, subsample)
            if len(valid_t) == 0:
                continue
            fwd_far  = day_cs[valid_t + h + k]
            fwd_near = day_cs[valid_t + h - k - 1]
            smooth_h = (fwd_far - fwd_near) / (2 * k + 1)
            delta = (smooth_h - day_signal[valid_t]).astype(np.float32)
            all_changes[h].append(delta[np.isfinite(delta)])

    for h in horizons:
        combined = np.concatenate(all_changes[h]) if all_changes[h] else np.array([0.0])
        if len(combined) < 2:
            thresholds[h] = 0.0
            continue
        q33 = float(np.percentile(combined, 100.0 / 3))
        q67 = float(np.percentile(combined, 200.0 / 3))
        thresholds[h] = (abs(q33) + q67) / 2.0

    return thresholds


# ── Section 3: Context window construction ────────────────────────────────────

def build_context_windows(
    signal: np.ndarray,
    mid_raw: np.ndarray,
    split_arr: np.ndarray,
    date_arr: np.ndarray,
    label_1000: np.ndarray,
    stride: int,
    T: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Stride through test set and build context windows.

    Context windows:
    - Test split days only
    - Position i within a day >= T  (full context available within same day)
    - label_1000 != -1  (not in NaN zone)
    - Strided by `stride` within each day

    Returns:
        global_indices  : [W]       — absolute row index in df for each window
        contexts        : list[W]   — each element is np.ndarray[T]
        signal_at_t     : [W]       — signal value at prediction point t
        mid_at_t        : [W]       — mid_raw value at prediction point t
    """
    global_indices: list[int] = []
    contexts: list[np.ndarray] = []
    signal_vals: list[float] = []
    mid_vals: list[float] = []

    for date in sorted(np.unique(date_arr)):
        day_mask = date_arr == date
        day_idx = np.where(day_mask)[0]

        if len(day_idx) == 0:
            continue
        if split_arr[day_idx[0]] != SPLIT_TEST:
            continue

        for local_i, global_t in enumerate(day_idx):
            if local_i < T:
                continue
            if label_1000[global_t] == -1:
                continue
            if (local_i - T) % stride != 0:
                continue
            global_indices.append(global_t)
            contexts.append(signal[global_t - T : global_t])
            signal_vals.append(float(signal[global_t]))
            mid_vals.append(float(mid_raw[global_t]))

    return (
        np.array(global_indices, dtype=np.int64),
        contexts,
        np.array(signal_vals, dtype=np.float32),
        np.array(mid_vals, dtype=np.float64),
    )


# ── Section 4: Prediction → class conversion ──────────────────────────────────

def predict_to_classes(
    pred_seqs: np.ndarray,   # [B, PRED_LEN]
    signal_at_t: np.ndarray, # [B]
    mid_at_t: np.ndarray,    # [B]
    thresholds: dict[int, float],
    signal_type: SignalType,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
) -> dict[int, np.ndarray]:
    """Convert TSFM multi-step predictions to 3-class labels.

    For each horizon h:
      smooth_pred = mean(pred_seqs[:, h-k-1 : h+k])   (11 values, 0-indexed)
      For mid:  pred_change = (smooth_pred - mid_at_t) / mid_at_t  (return)
      For ofi/imb: pred_change = smooth_pred - signal_at_t  (signal change)
      pred_class = 0 if pred_change < -γ_h, 2 if > +γ_h, else 1
    """
    results: dict[int, np.ndarray] = {}
    for h in horizons:
        lo = h - k - 1   # 0-indexed start of smoothing window  (h-6 for h=10,k=5)
        hi = h + k        # 0-indexed end (exclusive)            (h+5)
        smooth_pred = pred_seqs[:, lo:hi].mean(axis=1)  # [B]

        if signal_type == "mid":
            pred_change = (smooth_pred - mid_at_t) / mid_at_t
        else:
            pred_change = smooth_pred - signal_at_t

        gamma = thresholds[h]
        pred_class = np.where(
            pred_change < -gamma, np.int8(0),
            np.where(pred_change > gamma, np.int8(2), np.int8(1)),
        )
        results[h] = pred_class.astype(np.int8)
    return results


# Laplace smoothing α (additive count). With N=20 samples and 3 classes, this maps
# the empirical proba grid {0, 1/20, …, 1} to (count+1)/(N+3) ∈ [1/23, 21/23],
# eliminating hard zeros that would NaN-out log loss / cluster reliability bins.
PROBA_SMOOTHING_ALPHA: float = 1.0


def predict_to_proba_samples(
    pred_samples: np.ndarray,   # [B, S, PRED_LEN]
    signal_at_t: np.ndarray,    # [B]
    mid_at_t: np.ndarray,       # [B]
    thresholds: dict[int, float],
    signal_type: SignalType,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
    alpha: float = PROBA_SMOOTHING_ALPHA,
) -> dict[int, np.ndarray]:
    """For sample-based predictors: per-class probabilities with Laplace smoothing.

    For each horizon h, for each sample s:
      smooth_pred[s] = mean(pred_samples[:, s, h-k-1 : h+k])
      class[s] = thresholding rule (same as predict_to_classes)

    Then proba[c] = (count(class == c) + α) / (S + 3α).

    Returns dict[h] → [B, 3] float32 proba.
    """
    if pred_samples.ndim != 3:
        raise ValueError(f"pred_samples must be [B, S, PRED_LEN], got shape {pred_samples.shape}")
    B, S, _ = pred_samples.shape
    results: dict[int, np.ndarray] = {}
    for h in horizons:
        lo = h - k - 1
        hi = h + k
        smooth_pred = pred_samples[:, :, lo:hi].mean(axis=2)  # [B, S]

        if signal_type == "mid":
            pred_change = (smooth_pred - mid_at_t[:, None]) / mid_at_t[:, None]
        else:
            pred_change = smooth_pred - signal_at_t[:, None]

        gamma = thresholds[h]
        cls = np.where(
            pred_change < -gamma, 0,
            np.where(pred_change > gamma, 2, 1),
        ).astype(np.int8)  # [B, S]

        cnt = np.zeros((B, 3), dtype=np.float32)
        for c in (0, 1, 2):
            cnt[:, c] = (cls == c).sum(axis=1)
        proba = (cnt + alpha) / (S + 3.0 * alpha)
        results[h] = proba.astype(np.float32)
    return results


# ── Section 5: Model adapters ─────────────────────────────────────────────────

class ChronosAdapter:
    """Adapter for Amazon Chronos family: Chronos-T5, Chronos-Bolt, Chronos-2.

    Dispatches by model_id substring:
      chronos-t5-*   → ChronosPipeline    (autoregressive, sampled; uses num_samples)
      chronos-bolt-* → ChronosBoltPipeline (direct, deterministic; ignores num_samples)
      chronos-2*     → Chronos2Pipeline    (encoder-only, deterministic)
    """

    DEFAULT_MODEL_ID = "amazon/chronos-t5-tiny"

    def __init__(self, device: str = "cpu", num_samples: int = 1,
                 model_id: str = DEFAULT_MODEL_ID, torch_dtype=None):
        kw = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        if "chronos-2" in model_id:
            from chronos import Chronos2Pipeline
            self.pipeline = Chronos2Pipeline.from_pretrained(model_id, device_map=device, **kw)
            self._variant = "chronos2"
        elif "chronos-bolt" in model_id:
            from chronos import ChronosBoltPipeline
            self.pipeline = ChronosBoltPipeline.from_pretrained(model_id, device_map=device, **kw)
            self._variant = "bolt"
        else:
            from chronos import ChronosPipeline
            self.pipeline = ChronosPipeline.from_pretrained(model_id, device_map=device, **kw)
            self._variant = "t5"
        self.model_id = model_id
        self.model_revision = _hf_revision(model_id)
        self.model_variant = self._variant
        self._num_samples = num_samples
        dtype_str = str(torch_dtype).replace("torch.", "") if torch_dtype is not None else "float32"
        ns_note = f", num_samples={num_samples}" if self._variant == "t5" else " (deterministic)"
        print(f"  Chronos loaded ({model_id}, variant={self._variant}{ns_note}, dtype={dtype_str})")

    @property
    def produces_samples(self) -> bool:
        """T5 produces sample paths; Bolt and Chronos-2 are deterministic / quantile-only."""
        return self._variant == "t5"

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, pred_len]: median across samples (T5) or mean point forecast (Bolt/Chronos-2)."""
        import torch
        tensors = [torch.from_numpy(c.copy()) for c in contexts]
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="We recommend keeping prediction length")
            if self._variant == "t5":
                samples = self.pipeline.predict(
                    tensors, prediction_length=pred_len, num_samples=self._num_samples
                )
                return np.median(samples.cpu().numpy(), axis=1).astype(np.float32)
            if self._variant == "bolt":
                # ChronosBoltPipeline.predict_quantiles → (quantiles, mean); mean: [B, pred_len].
                _, mean = self.pipeline.predict_quantiles(tensors, prediction_length=pred_len)
                return mean.cpu().numpy().astype(np.float32)
            # Chronos2Pipeline.predict_quantiles → (list[Tensor], list[Tensor]).
            # Each mean tensor has shape [n_variates, pred_len]; we feed univariate series so n_variates=1.
            _, mean_list = self.pipeline.predict_quantiles(tensors, prediction_length=pred_len)
            out = np.stack(
                [np.asarray(m.cpu().numpy()).reshape(-1, pred_len)[0] for m in mean_list],
                axis=0,
            )
            return out.astype(np.float32)

    def predict_batch_samples(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, num_samples, pred_len] sample paths. T5 only."""
        if self._variant != "t5":
            raise NotImplementedError(f"variant={self._variant} is deterministic / quantile-only")
        import torch
        tensors = [torch.from_numpy(c.copy()) for c in contexts]
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="We recommend keeping prediction length")
            samples = self.pipeline.predict(
                tensors, prediction_length=pred_len, num_samples=self._num_samples,
            )
        return samples.cpu().numpy().astype(np.float32)


class TimesFMAdapter:
    """Adapter for Google TimesFM 2.5 (timesfm package >= 2.0)."""

    MODEL_ID = "google/timesfm-2.5-200m-pytorch"

    def __init__(
        self,
        context_len: int = 512,
        pred_len: int = PRED_LEN,
        device: str = "cpu",
        batch_size: int = 32,
    ):
        import timesfm

        self.model_id = self.MODEL_ID
        self.model_revision = _hf_revision(self.MODEL_ID)
        self.model_variant = None
        # `per_core_batch_size` defaults to 1 in `timesfm.ForecastConfig`. With that
        # default, `tfm.forecast(...)` decodes one input at a time even when the caller
        # passes a list of 32 contexts — the ~32x slowdown that drove ETAs into the
        # tens-of-hours range. We pin it to our actual batch_size so a single
        # `predict_batch` call becomes a single batched GPU forward.
        self._compile_batch_size = max(1, int(batch_size))
        self.forecast_config = {
            "max_context": int(context_len),
            "max_horizon": int(pred_len),
            "normalize_inputs": True,
            "use_continuous_quantile_head": True,
            "force_flip_invariance": True,
            "infer_is_positive": True,
            "fix_quantile_crossing": True,
            "per_core_batch_size": self._compile_batch_size,
        }
        self.tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.MODEL_ID)
        self.tfm.compile(
            timesfm.ForecastConfig(
                max_context=context_len,
                max_horizon=pred_len,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
                per_core_batch_size=self._compile_batch_size,
            )
        )
        # `TimesFM_2p5_200M_torch` is a wrapper, not an nn.Module — only the inner
        # `self.tfm.model` is. timesfm's load_checkpoint already places that inner
        # module on `cuda:0` when CUDA is available, so we just verify / move it
        # explicitly for the requested device and assert it landed there.
        import torch as _torch
        if "cuda" in device:
            if not _torch.cuda.is_available():
                raise RuntimeError("device='cuda' but torch.cuda.is_available() is False")
            self.tfm.model = self.tfm.model.to(_torch.device(device))
        else:
            self.tfm.model = self.tfm.model.to(_torch.device("cpu"))
        _weight_device = next(self.tfm.model.parameters()).device
        self._pred_len = pred_len
        print(
            f"  TimesFM loaded ({self.MODEL_ID})  "
            f"[device={_weight_device}, per_core_batch={self._compile_batch_size}]",
            flush=True,
        )

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, pred_len] point forecasts."""
        point_forecast, _quantile_forecast = self.tfm.forecast(
            horizon=pred_len,
            inputs=contexts,
        )
        return np.asarray(point_forecast, dtype=np.float32)[:, :pred_len]


class MoiraiAdapter:
    """Adapter for Salesforce Moirai-2 (uni2ts package, Python ≤3.12)."""

    MODEL_ID = "Salesforce/moirai-2.0-R-small"

    def __init__(
        self,
        context_len: int = 512,
        pred_len: int = PRED_LEN,
        device: str = "cpu",
        predictor_batch_size: int = 32,
    ):
        from uni2ts.model.moirai.module import MoiraiModule
        from uni2ts.model.moirai import MoiraiForecast
        from uni2ts.distribution import StudentTOutput
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        import json as _json

        self.model_id = self.MODEL_ID
        self.model_revision = _hf_revision(self.MODEL_ID)
        self.model_variant = None

        # Download config and weights
        cfg_path = hf_hub_download(repo_id=self.MODEL_ID, filename="config.json")
        with open(cfg_path) as f:
            cfg = _json.load(f)

        module = MoiraiModule(
            distr_output=StudentTOutput(),
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            patch_sizes=(cfg["patch_size"],),
            max_seq_len=cfg["max_seq_len"],
            attn_dropout_p=float(cfg.get("attn_dropout_p", 0.0)),
            dropout_p=float(cfg.get("dropout_p", 0.0)),
            scaling=bool(cfg.get("scaling", True)),
        )
        weights_path = hf_hub_download(repo_id=self.MODEL_ID, filename="model.safetensors")
        module.load_state_dict(load_file(weights_path), strict=False)

        self.model = MoiraiForecast(
            prediction_length=pred_len,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
            context_length=context_len,
            module=module,
        )
        self.model.eval()
        self._pred_len = pred_len
        self._batch_size_for_predictor = max(1, int(predictor_batch_size))
        import torch as _torch

        self._device = device
        if "cuda" in device and _torch.cuda.is_available():
            self.model = self.model.to(_torch.device(device))
        elif "cuda" in device and not _torch.cuda.is_available():
            print("  Warning: --device cuda but CUDA not available; using CPU", flush=True)
            self._device = "cpu"
        print(
            f"  Moirai-2 loaded ({self.MODEL_ID})  "
            f"[device={self._device}, predictor_batch={self._batch_size_for_predictor}]",
            flush=True,
        )

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, pred_len] mean-of-samples predictions."""
        import pandas as pd
        from gluonts.dataset.common import ListDataset

        dataset = ListDataset(
            [{"target": c.astype(np.float32),
              "start": pd.Period("2024-01-01", freq="T")}
             for c in contexts],
            freq="T",
        )
        bs = min(len(contexts), self._batch_size_for_predictor)
        try:
            predictor = self.model.create_predictor(batch_size=bs, device=self._device)
        except TypeError:
            predictor = self.model.create_predictor(batch_size=bs)
        forecasts = list(predictor.predict(dataset))
        # forecasts[i].mean: [pred_len]  (mean of 100 samples)
        result = np.array([f.mean for f in forecasts], dtype=np.float32)
        return result[:, :pred_len]


class TotoAdapter:
    """Adapter for Datadog Toto (toto-ts package).

    ``forecaster.forecast`` natively accepts a ``[B, V, L]`` batch — the upstream
    quick-start loops series-by-series, but batching is documented and supported.
    We chunk by ``micro_batch_size`` so the effective GPU batch
    (B * num_samples) stays bounded, and wrap the call in bf16 autocast on CUDA.
    ``toto.compile()`` is officially supported and enabled when available.
    """

    MODEL_ID = "Datadog/Toto-Open-Base-1.0"

    def __init__(self, device: str = "cpu", num_samples: int = 20,
                 model_id: str = MODEL_ID, micro_batch_size: int = 8):
        import torch as _torch
        from toto.model.toto import Toto
        from toto.inference.forecaster import TotoForecaster

        self._torch = _torch
        self._device = device
        self._num_samples = num_samples
        self._micro_batch_size = max(1, micro_batch_size)

        self.model_id = model_id
        self.model_revision = _hf_revision(model_id)
        self.model_variant = None

        toto = Toto.from_pretrained(model_id).to(device)
        # torch.compile is officially supported (Datadog README) — warmup is paid
        # once on first forecast call.
        self._compiled = False
        if "cuda" in device:
            try:
                toto.compile()
                self._compiled = True
            except Exception as e:
                print(f"  Toto.compile() skipped: {e}")
        self._forecaster = TotoForecaster(toto.model)
        if "cuda" in device and _torch.cuda.is_bf16_supported():
            self._autocast_dtype = _torch.bfloat16
        else:
            self._autocast_dtype = None
        print(
            f"  Toto loaded ({model_id}, num_samples={num_samples}, "
            f"micro_batch={self._micro_batch_size}, compiled={self._compiled}, "
            f"autocast={self._autocast_dtype})"
        )

    produces_samples = True

    def _build_inputs(self, sub: list[np.ndarray]):
        """Pack a micro-batch of contexts into a MaskedTimeseries on self._device."""
        from toto.data.util.dataset import MaskedTimeseries
        stack = np.stack(sub, axis=0).astype(np.float32)                          # [B, L]
        series = self._torch.from_numpy(stack).unsqueeze(1).to(self._device)      # [B, 1, L]
        padding_mask = self._torch.ones_like(series, dtype=self._torch.bool)
        id_mask = self._torch.zeros(series.shape, dtype=self._torch.long, device=self._device)
        ts_sec = self._torch.zeros(series.shape, dtype=self._torch.long, device=self._device)
        # forecaster expects time_interval_seconds shape [batch, variates] (einops
        # "batch variates -> ..."), so we pass [B, V=1] not [B].
        interval = self._torch.full(
            (series.shape[0], series.shape[1]), 1,
            dtype=self._torch.long, device=self._device,
        )
        return MaskedTimeseries(
            series=series,
            padding_mask=padding_mask,
            id_mask=id_mask,
            timestamp_seconds=ts_sec,
            time_interval_seconds=interval,
        )

    def _forecast_one(self, inputs, pred_len: int):
        """Run a single forecaster call inside the appropriate autocast context."""
        with self._torch.no_grad():
            if self._autocast_dtype is not None:
                with self._torch.autocast(device_type="cuda", dtype=self._autocast_dtype):
                    return self._forecaster.forecast(
                        inputs,
                        prediction_length=pred_len,
                        num_samples=self._num_samples,
                        samples_per_batch=self._num_samples,
                    )
            return self._forecaster.forecast(
                inputs,
                prediction_length=pred_len,
                num_samples=self._num_samples,
                samples_per_batch=self._num_samples,
            )

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        if not contexts:
            return np.zeros((0, pred_len), dtype=np.float32)

        parts: list[np.ndarray] = []
        for i in range(0, len(contexts), self._micro_batch_size):
            sub = contexts[i : i + self._micro_batch_size]
            inputs = self._build_inputs(sub)
            forecast = self._forecast_one(inputs, pred_len)
            # forecast.median: [B, V=1, pred_len] (or [B, pred_len] in older builds)
            med = forecast.median.float().cpu().numpy()
            if med.ndim == 3:
                med = med.squeeze(1)
            parts.append(med.astype(np.float32)[:, :pred_len])
        return np.concatenate(parts, axis=0)

    def predict_batch_samples(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, num_samples, pred_len] sample paths (Toto.forecast emits samples)."""
        if not contexts:
            return np.zeros((0, self._num_samples, pred_len), dtype=np.float32)

        parts: list[np.ndarray] = []
        for i in range(0, len(contexts), self._micro_batch_size):
            sub = contexts[i : i + self._micro_batch_size]
            B = len(sub)
            inputs = self._build_inputs(sub)
            forecast = self._forecast_one(inputs, pred_len)
            # Toto Forecast exposes .samples; common shapes:
            #   [num_samples, B, V=1, pred_len]   (sample-first)
            #   [B, num_samples, V=1, pred_len]
            #   [num_samples, B, pred_len]        (older builds)
            samples = getattr(forecast, "samples", None)
            if samples is None:
                raise RuntimeError(
                    "Toto forecast object has no .samples attribute — cannot compute pred_proba."
                )
            arr = samples.float().cpu().numpy()
            arr = self._to_bsl(arr, B=B, S=self._num_samples, L=pred_len)
            parts.append(arr.astype(np.float32))
        return np.concatenate(parts, axis=0)

    @staticmethod
    def _to_bsl(arr: np.ndarray, B: int, S: int, L: int) -> np.ndarray:
        """Coerce a Toto samples ndarray to canonical [B, S, L]."""
        # Drop the singleton variates axis if present.
        if arr.ndim == 4:
            # find variates dim of size 1 and squeeze
            squeezable = [ax for ax in range(4) if arr.shape[ax] == 1]
            for ax in reversed(squeezable):
                arr = np.squeeze(arr, axis=ax)
                if arr.ndim == 3:
                    break
        if arr.ndim != 3:
            raise RuntimeError(f"Unexpected Toto samples shape {arr.shape}; expected 3D after squeeze.")
        # Identify which axis is B vs S vs L by matching sizes.
        # L is the longest and matches pred_len.
        # B and S match their requested values.
        target = (B, S, L)
        if arr.shape == target:
            return arr
        # Try to find a permutation matching (B, S, L).
        perm = []
        used = set()
        for size in target:
            for ax in range(3):
                if ax in used:
                    continue
                if arr.shape[ax] == size:
                    perm.append(ax)
                    used.add(ax)
                    break
            else:
                raise RuntimeError(
                    f"Cannot align Toto samples shape {arr.shape} to (B={B}, S={S}, L={L})."
                )
        return arr.transpose(perm)[:, :, :L]


class LagLlamaAdapter:
    """Adapter for Lag-Llama (GluonTS-based, requires cloned repo on sys.path)."""

    CKPT_PATH = "lag-llama.ckpt"

    def __init__(self, context_len: int = 512, pred_len: int = PRED_LEN,
                 device: str = "cpu", ckpt_path: str = CKPT_PATH,
                 num_samples: int = 20, batch_size: int = 32):
        import torch as _torch
        from lag_llama.gluon.estimator import LagLlamaEstimator

        self.model_id = "time-series-foundation-models/Lag-Llama"
        self.ckpt_path = Path(ckpt_path)
        self.model_revision = _hf_revision(self.model_id)
        self.model_variant = None

        self._torch = _torch
        self._device = device
        self._num_samples = num_samples
        # torch 2.6+ defaults weights_only=True; Lightning's internal load
        # (inside create_lightning_module) doesn't expose that flag.
        # Force weights_only=False while we build the estimator — the
        # Lag-Llama checkpoint is a trusted HF-hub download.
        _orig_torch_load = _torch.load

        def _trusted_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)

        _torch.load = _trusted_load
        try:
            ckpt = _torch.load(str(self.ckpt_path), map_location=device)
            model_kwargs = ckpt["hyper_parameters"]["model_kwargs"]
            estimator = LagLlamaEstimator(
                ckpt_path=str(self.ckpt_path),
                prediction_length=pred_len,
                context_length=context_len,
                nonnegative_pred_samples=False,
                num_parallel_samples=num_samples,
                device=_torch.device(device),
                input_size=model_kwargs["input_size"],
                n_layer=model_kwargs["n_layer"],
                n_embd_per_head=model_kwargs["n_embd_per_head"],
                n_head=model_kwargs["n_head"],
                scaling=model_kwargs["scaling"],
                time_feat=model_kwargs["time_feat"],
                batch_size=batch_size,
            )
            # KV-cache: ~10× faster autoregressive decode at pred_len=1005.
            # Off by default upstream; safe to enable since PR #84 (2024-06).
            lightning_module = estimator.create_lightning_module(use_kv_cache=True)
            # Lag-Llama's estimator.device isn't always propagated to the
            # Lightning module by create_predictor — move it explicitly so
            # inference actually runs on GPU.
            if "cuda" in device:
                lightning_module = lightning_module.to(device)
            self._predictor = estimator.create_predictor(
                estimator.create_transformation(),
                lightning_module,
            )
        finally:
            _torch.load = _orig_torch_load
        self._pred_len = pred_len
        # bf16 autocast on CUDA — Lag-Llama is FP32 upstream, no SDPA/flash hooks.
        # Adapter wraps the predict call so the GluonTS forward runs in bf16.
        if "cuda" in device and _torch.cuda.is_bf16_supported():
            self._autocast_dtype = _torch.bfloat16
        else:
            self._autocast_dtype = None
        # Verify where the weights actually live.
        try:
            _param_device = next(lightning_module.parameters()).device
        except StopIteration:
            _param_device = "unknown"
        print(
            f"  Lag-Llama loaded ({self.ckpt_path}, num_samples={num_samples}, "
            f"param_device={_param_device}, kv_cache=True, "
            f"autocast={self._autocast_dtype})"
        )

    produces_samples = True

    def _run_forecasts(self, contexts: list[np.ndarray]):
        import pandas as pd
        from gluonts.dataset.common import ListDataset

        dataset = ListDataset(
            [{"target": c.astype(np.float32),
              "start": pd.Period("2024-01-01", freq="T")}
             for c in contexts],
            freq="T",
        )
        if self._autocast_dtype is not None:
            with self._torch.no_grad(), self._torch.autocast(
                device_type="cuda", dtype=self._autocast_dtype
            ):
                return list(self._predictor.predict(dataset))
        with self._torch.no_grad():
            return list(self._predictor.predict(dataset))

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        forecasts = self._run_forecasts(contexts)
        result = np.array([np.median(f.samples, axis=0) for f in forecasts],
                          dtype=np.float32)
        return result[:, :pred_len]

    def predict_batch_samples(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, num_samples, pred_len]. GluonTS SampleForecast.samples is [S, pred_len]."""
        forecasts = self._run_forecasts(contexts)
        # Stack to [B, S, pred_len] — pad/truncate S in case GluonTS returns fewer.
        out = np.stack(
            [np.asarray(f.samples, dtype=np.float32)[:, :pred_len] for f in forecasts],
            axis=0,
        )
        return out


class SundialAdapter:
    """Adapter for Sundial (HuggingFace transformers).

    Long autoregressive ``generate`` (``max_new_tokens`` ≈ PRED_LEN) with
    ``num_samples`` > 1 is memory-heavy.  Callers may pass a large
    ``--batch-size`` for scheduling; we chunk internally using
    ``micro_batch_size`` so each ``generate`` stays small (avoids SIGKILL / OOM).
    """

    MODEL_ID = "thuml/sundial-base-128m"

    def __init__(
        self,
        num_samples: int = 20,
        model_id: str = MODEL_ID,
        device: str = "cpu",
        micro_batch_size: int = 4,
    ):
        import torch as _torch
        from transformers import AutoModelForCausalLM

        self._torch = _torch
        self._device = device
        self._num_samples = num_samples
        self._micro_batch_size = max(1, micro_batch_size)
        self.model_id = model_id
        self.model_revision = _hf_revision(model_id)
        self.model_variant = None
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True,
        )
        if "cuda" in device:
            self._model = self._model.to(device)
            self._autocast_dtype = (
                _torch.bfloat16
                if _torch.cuda.is_bf16_supported()
                else _torch.float16
            )
        else:
            self._autocast_dtype = None
        self._model.eval()
        print(
            f"  Sundial loaded ({model_id}, num_samples={num_samples}, "
            f"micro_batch={self._micro_batch_size}, "
            f"dtype={self._autocast_dtype})",
        )

    produces_samples = True

    def _generate(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Run generate() over micro-batches and return [B, num_samples, pred_len]."""
        parts: list[np.ndarray] = []
        for i in range(0, len(contexts), self._micro_batch_size):
            sub = contexts[i : i + self._micro_batch_size]
            lookback = self._torch.from_numpy(
                np.array(sub, dtype=np.float32)
            ).to(self._device)
            with self._torch.no_grad():
                if self._autocast_dtype is not None:
                    with self._torch.autocast(
                        device_type="cuda", dtype=self._autocast_dtype
                    ):
                        output = self._model.generate(
                            lookback,
                            max_new_tokens=pred_len,
                            num_samples=self._num_samples,
                        )
                else:
                    output = self._model.generate(
                        lookback,
                        max_new_tokens=pred_len,
                        num_samples=self._num_samples,
                    )
            # output: [B, num_samples, pred_len]
            parts.append(output.float().cpu().numpy().astype(np.float32)[:, :, :pred_len])
        return np.concatenate(parts, axis=0)

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        if not contexts:
            return np.zeros((0, pred_len), dtype=np.float32)
        samples = self._generate(contexts, pred_len)         # [B, S, L]
        return np.median(samples, axis=1).astype(np.float32)

    def predict_batch_samples(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, num_samples, pred_len]."""
        if not contexts:
            return np.zeros((0, self._num_samples, pred_len), dtype=np.float32)
        return self._generate(contexts, pred_len)


class NaiveAdapter:
    """Naive persistence baseline: m_hat(t+h) = m(t) for all h.

    Always predicts no change. Used as a forecasting-metric floor
    (MAE/RMSE comparison). Classification output will be all-stationary.
    """

    def __init__(self) -> None:
        self.model_id = "naive/persistence"
        self.model_revision = None
        self.model_variant = None
        print("  Naive baseline loaded (persistence)")

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        last_vals = np.array([c[-1] for c in contexts], dtype=np.float32)
        return np.tile(last_vals[:, None], (1, pred_len))


class FinCastAdapter:
    """Adapter for FinCast (Vincent05R/FinCast, ~1B-param decoder MoE).

    Finance-pretrained TSFM (CIKM 2025). The FinCast pretraining corpus spans
    "stocks, crypto, futures, forex" — some overlap with NASDAQ 2024 is possible,
    so the zero-shot row carries a documented data-leakage caveat.

    Requires the FinCast repo to be cloned and its `src/` on PYTHONPATH; the repo
    is not pip-installable. See notebooks/tsfm/colab_run_fincast.ipynb for the
    Colab setup.

    `forecast_mode="mean"` returns a mean tensor [B, H] from FinCast's quantile
    head — we use it directly as the point forecast. `load_from_compile=False`
    so variable-sized tail batches do not require padding.
    """

    MODEL_ID = "Vincent05R/FinCast"

    def __init__(
        self,
        context_len: int = 512,
        pred_len: int = PRED_LEN,
        device: str = "cpu",
        batch_size: int = 32,
        model_path: str = MODEL_ID,
    ) -> None:
        from types import SimpleNamespace
        import sys as _sys, os as _os
        # `inference_utils.py` lives at <repo>/src/tools/ and does a bare
        # `from ffm import ...`, where `ffm` is at <repo>/src/ffm/. So <repo>/src
        # must be on sys.path in addition to <repo>. If the user only put the
        # repo root on PYTHONPATH, find it and inject <repo>/src ourselves.
        for _entry in list(_sys.path) + _os.environ.get("PYTHONPATH", "").split(_os.pathsep):
            if not _entry:
                continue
            _src = _os.path.join(_entry, "src")
            if _os.path.isdir(_os.path.join(_src, "ffm")) and _src not in _sys.path:
                _sys.path.insert(0, _src)
                break
        try:
            from src.tools.inference_utils import get_model_api, get_forecasts_f  # FinCast repo
        except ImportError as e:
            raise ImportError(
                "FinCast adapter requires the FinCast repo on PYTHONPATH. "
                "Run: git clone https://github.com/vincent05r/FinCast-fts && "
                "export PYTHONPATH=$(pwd)/FinCast-fts:$(pwd)/FinCast-fts/src:$PYTHONPATH"
            ) from e
        import torch as _torch

        self._torch = _torch
        self._device = device
        self._pred_len = int(pred_len)
        self._context_len = int(context_len)
        self._batch_size = max(1, int(batch_size))
        self.model_id = model_path
        self.model_revision = _hf_revision(model_path)
        self.model_variant = None

        # FinCast's loader does `torch.load(checkpoint)` directly, so model_path
        # must be a local file. Resolve HF repo IDs (e.g. "Vincent05R/FinCast")
        # to a downloaded `v1.pth` via huggingface_hub.
        checkpoint_path = model_path
        if not _os.path.exists(checkpoint_path) and "/" in model_path and model_path.count("/") == 1:
            from huggingface_hub import hf_hub_download
            checkpoint_path = hf_hub_download(repo_id=model_path, filename="v1.pth")

        config = SimpleNamespace(
            model_version="v1",
            model_path=checkpoint_path,
            context_len=self._context_len,
            horizon_len=self._pred_len,
            num_experts=4,
            gating_top_n=2,
            backend="gpu" if "cuda" in device else "cpu",
            batch_size=self._batch_size,
            load_from_compile=False,
            forecast_mode="mean",
        )
        self._model_api = get_model_api(config)
        self._get_forecasts_f = get_forecasts_f
        print(
            f"  FinCast loaded ({model_path} -> {checkpoint_path}, "
            f"ctx={self._context_len}, pred_len={self._pred_len}, "
            f"batch={self._batch_size})",
            flush=True,
        )

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, pred_len] point forecasts (mean head of FinCast quantile output)."""
        if not contexts:
            return np.zeros((0, pred_len), dtype=np.float32)
        # FinCast's forecast() iterates `list(past)` and does `np.array(row)` on
        # each row, which fails on CUDA tensors. Inputs must stay CPU-side; the
        # model itself was loaded on GPU via backend="gpu" and handles the move
        # internally.
        past = self._torch.from_numpy(np.asarray(contexts, dtype=np.float32))  # [B, L]
        # LOB events are irregular; FinCast's freq embedding has no natural choice.
        # We use the zero placeholder consistently across all symbols/horizons.
        freq = self._torch.zeros(past.shape[0], 1, dtype=self._torch.float32)
        with self._torch.no_grad():
            mean_out, _full_out = self._get_forecasts_f(self._model_api, past, freq)
        # forecast_mode="mean" returns ndarray directly; "median"/raw modes
        # return tensors. Handle both.
        if isinstance(mean_out, self._torch.Tensor):
            out = mean_out.detach().cpu().numpy()
        else:
            out = np.asarray(mean_out)
        out = out.astype(np.float32)
        return out[:, :pred_len]


class FlowStateAdapter:
    """Adapter for IBM FlowState (ibm-research/flowstate, ~9M-param SSM).

    Sampling-rate-invariant state-space model (NeurIPS 2025), currently #2 on
    GIFT-Eval zero-shot. Output is 9 quantiles per step; we take the median
    (idx 4) as the point forecast to match the existing adapter contract.

    ctx=512 is below FlowState's typical regime (2048+), so the main-table row
    is run at the thesis-fixed 512 alongside other TSFMs and a separate ctx
    sweep over {512, 1024, 2048, 4096} is reported in the sensitivity study.

    `scale_factor` interpolates between training and inference sampling rates;
    FlowState was not trained on LOB-rate data, so no single value is "correct."
    We use 1.0 (no time-scale shift) for cross-symbol consistency.
    """

    MODEL_ID = "ibm-research/flowstate"
    REVISION = "r1.1"
    SCALE_FACTOR_DEFAULT = 1.0

    def __init__(
        self,
        context_len: int = 512,
        pred_len: int = PRED_LEN,
        device: str = "cpu",
        scale_factor: float = SCALE_FACTOR_DEFAULT,
        model_id: str = MODEL_ID,
        revision: str = REVISION,
        micro_batch_size: int = 4,
    ) -> None:
        try:
            from tsfm_public import FlowStateForPrediction
        except ImportError as e:
            raise ImportError(
                "FlowState adapter requires the `tsfm_public` library. "
                "Install with: pip install 'git+https://github.com/ibm-granite/granite-tsfm.git@gift-flowstate'"
            ) from e
        import torch as _torch

        self._torch = _torch
        self._device = device
        self._pred_len = int(pred_len)
        self._context_len = int(context_len)
        self._scale_factor = float(scale_factor)
        # SSM kernel FFT scratch scales with (ctx+pred_len) and effective batch;
        # at pred_len=1005 + ctx=512 a full batch_size=32 forward OOMs a 24GB GPU,
        # so we chunk the outer batch into micro-batches.
        self._micro_batch_size = max(1, int(micro_batch_size))
        self.model_id = model_id
        self.model_revision = revision
        self.model_variant = None

        self._model = FlowStateForPrediction.from_pretrained(model_id, revision=revision)
        if "cuda" in device:
            self._model = self._model.to(device)
        self._model.eval()
        print(
            f"  FlowState loaded ({model_id}@{revision}, ctx={self._context_len}, "
            f"pred_len={self._pred_len}, scale_factor={self._scale_factor}, "
            f"micro_batch={self._micro_batch_size})",
            flush=True,
        )

    def _predict_chunk(self, arr: np.ndarray, pred_len: int) -> np.ndarray:
        # FlowState expects (L, B, C) with batch_first=False
        ts = self._torch.from_numpy(arr).unsqueeze(-1).transpose(0, 1)  # [L, B, 1]
        if "cuda" in self._device:
            ts = ts.to(self._device)
        with self._torch.no_grad():
            forecast = self._model(
                ts,
                scale_factor=self._scale_factor,
                prediction_length=pred_len,
                batch_first=False,
            )
        # FlowStateForPredictionOutput.prediction_outputs:
        # (B, 9 quantiles, pred_len, 1); idx 4 of 9 = median.
        preds = forecast.prediction_outputs
        out = preds[:, 4, :, 0].detach().cpu().numpy().astype(np.float32)
        del forecast, preds, ts
        if "cuda" in self._device:
            self._torch.cuda.empty_cache()
        return out[:, :pred_len]

    def predict_batch(self, contexts: list[np.ndarray], pred_len: int) -> np.ndarray:
        """Returns [B, pred_len] point forecasts (median across the 9-quantile output)."""
        if not contexts:
            return np.zeros((0, pred_len), dtype=np.float32)
        arr = np.asarray(contexts, dtype=np.float32)  # [B, L]
        n = arr.shape[0]
        if n <= self._micro_batch_size:
            return self._predict_chunk(arr, pred_len)
        parts: list[np.ndarray] = []
        for i in range(0, n, self._micro_batch_size):
            parts.append(self._predict_chunk(arr[i : i + self._micro_batch_size], pred_len))
        return np.concatenate(parts, axis=0)


ADAPTER_CLASSES = {
    "chronos2":  ChronosAdapter,
    "timesfm":   TimesFMAdapter,
    "moirai2":   MoiraiAdapter,
    "toto":      TotoAdapter,
    "lagllama":  LagLlamaAdapter,
    "sundial":   SundialAdapter,
    "fincast":   FinCastAdapter,
    "flowstate": FlowStateAdapter,
    "naive":     NaiveAdapter,
}

# ── Section 6: Experiment runner ──────────────────────────────────────────────

def run_experiment(
    adapter,
    model_name: str,
    signal_type: SignalType,
    symbol: str,
    signal: np.ndarray,
    mid_raw: np.ndarray,
    labels_arr: np.ndarray,     # [N, len(HORIZONS)]
    ts_event_arr: np.ndarray,
    date_arr: np.ndarray,
    split_arr: np.ndarray,
    thresholds: dict[int, float],
    stride: int,
    T: int,
    batch_size: int,
    output_dir: Path,
    processed_dir: Path,
    num_samples: int,
    device: str,
    torch_dtype_str: str,
    keep_last_days: int | None,
    threshold_source: str,
) -> None:
    """Run a single (model, signal, symbol) experiment and save predictions."""

    out_dir = output_dir / model_name / signal_type / symbol / f"ctx{T}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "predictions.parquet"

    label_1000 = labels_arr[:, HORIZONS.index(1000)]

    print(f"  Building context windows (T={T}, stride={stride})...", flush=True)
    global_indices, contexts, signal_at_t, mid_at_t = build_context_windows(
        signal, mid_raw, split_arr, date_arr, label_1000, stride, T
    )
    n_windows = len(global_indices)
    print(f"  {n_windows} windows to predict", flush=True)

    if n_windows == 0:
        print("  No valid windows — skipping.", flush=True)
        return

    produces_samples = bool(getattr(adapter, "produces_samples", False))
    if produces_samples:
        print(
            f"  Sample-based predictor → writing pred_proba_* "
            f"(Laplace α={PROBA_SMOOTHING_ALPHA}, N={num_samples})",
            flush=True,
        )

    # Pre-allocate output arrays
    n_rows = n_windows * len(HORIZONS)
    ts_out      = np.empty(n_rows, dtype="datetime64[ns]")
    horizon_out = np.empty(n_rows, dtype=np.int16)
    true_out    = np.empty(n_rows, dtype=np.int8)
    pred_out    = np.empty(n_rows, dtype=np.int8)
    ret_out     = np.empty(n_rows, dtype=np.float32)
    pred_smooth_out   = np.empty(n_rows, dtype=np.float64)
    actual_smooth_out = np.empty(n_rows, dtype=np.float64)
    date_out    = np.empty(n_rows, dtype=object)
    # Probabilities: NaN for deterministic adapters (evaluator skips those entries
    # in the calibration block by checking PROBA_COLS for NaN-free rows).
    proba_out   = np.full((n_rows, 3), np.nan, dtype=np.float32)

    row = 0
    n_batches = (n_windows + batch_size - 1) // batch_size
    t0 = time.time()

    for b_idx in range(n_batches):
        bs = b_idx * batch_size
        be = min(bs + batch_size, n_windows)
        batch_global = global_indices[bs:be]
        batch_ctxs   = contexts[bs:be]
        batch_sig_t  = signal_at_t[bs:be]
        batch_mid_t  = mid_at_t[bs:be]

        if produces_samples:
            pred_samples = adapter.predict_batch_samples(batch_ctxs, PRED_LEN)  # [B, S, 1005]
            # Point forecast for pred_mid_smooth / pred_return — keep median of samples
            # (matches the prior point-forecast convention so deterministic columns stay comparable).
            pred_seqs = np.median(pred_samples, axis=1).astype(np.float32)
            proba_per_h = predict_to_proba_samples(
                pred_samples, batch_sig_t, batch_mid_t, thresholds, signal_type,
            )
            # pred_class = argmax of smoothed proba (apples-to-apples with deepLOB/deepVOL,
            # which do argmax(softmax(logits))).
            pred_classes = {h: np.argmax(proba_per_h[h], axis=1).astype(np.int8) for h in HORIZONS}
        else:
            pred_seqs = adapter.predict_batch(batch_ctxs, PRED_LEN)   # [B, 1005]
            pred_classes = predict_to_classes(
                pred_seqs, batch_sig_t, batch_mid_t, thresholds, signal_type
            )
            proba_per_h = None

        B = len(batch_global)
        for h_idx, h in enumerate(HORIZONS):
            lo = row + h_idx * B
            hi = lo + B
            ts_out[lo:hi]      = ts_event_arr[batch_global]
            horizon_out[lo:hi] = h
            true_out[lo:hi]    = labels_arr[batch_global, h_idx]
            pred_out[lo:hi]    = pred_classes[h]
            if proba_per_h is not None:
                proba_out[lo:hi, :] = proba_per_h[h]
            win_lo = h - SMOOTH_K - 1
            win_hi = h + SMOOTH_K
            smooth = pred_seqs[:, win_lo:win_hi].mean(axis=1)
            if signal_type == "mid":
                ret_out[lo:hi] = ((smooth - batch_mid_t) / batch_mid_t).astype(np.float32)
            else:
                ret_out[lo:hi] = (smooth - batch_sig_t).astype(np.float32)
            pred_smooth_out[lo:hi] = smooth
            # Actual smoothed mid-price at t+h (for forecasting metrics)
            actual_smooth = np.array([
                mid_raw[g + h - SMOOTH_K : g + h + SMOOTH_K + 1].mean()
                for g in batch_global
            ])
            actual_smooth_out[lo:hi] = actual_smooth
            date_out[lo:hi] = date_arr[batch_global]

        row += len(HORIZONS) * B

        elapsed = time.time() - t0
        rate = (b_idx + 1) / elapsed
        eta = (n_batches - b_idx - 1) / rate if rate > 0 else 0
        print(
            f"  [{b_idx+1}/{n_batches}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s",
            end="\r", flush=True,
        )

    print(flush=True)

    # Rearrange: output is grouped by horizon first, re-sort by ts_event
    sort_order = np.argsort(ts_out[:row], kind='stable')
    proba_sorted = proba_out[:row][sort_order]
    table = pa.table({
        "ts_event":         pa.array(ts_out[:row][sort_order]),
        "horizon":          pa.array(horizon_out[:row][sort_order]),
        "true_label":       pa.array(true_out[:row][sort_order]),
        "pred_class":       pa.array(pred_out[:row][sort_order]),
        "pred_proba_0":     pa.array(proba_sorted[:, 0]),
        "pred_proba_1":     pa.array(proba_sorted[:, 1]),
        "pred_proba_2":     pa.array(proba_sorted[:, 2]),
        "pred_return":      pa.array(ret_out[:row][sort_order]),
        "pred_mid_smooth":  pa.array(pred_smooth_out[:row][sort_order]),
        "actual_mid_smooth": pa.array(actual_smooth_out[:row][sort_order]),
        "date":             pa.array(date_out[:row][sort_order]),
        "split":            pa.array(np.full(row, "test", dtype=object)),
    })
    provenance = build_run_metadata(
        adapter=adapter,
        model_name=model_name,
        signal_type=signal_type,
        symbol=symbol,
        context_len=T,
        pred_len=PRED_LEN,
        smooth_k=SMOOTH_K,
        stride=stride,
        horizons=list(HORIZONS),
        thresholds=thresholds,
        threshold_source=threshold_source,
        num_samples=num_samples,
        torch_dtype_str=torch_dtype_str,
        batch_size=batch_size,
        device=device,
        keep_last_days=keep_last_days,
        processed_dir=processed_dir,
        seed=SEED,
        produces_samples=produces_samples,
    )
    base_meta = dict(table.schema.metadata or {})
    base_meta[b"tsfm_run"] = json.dumps(provenance, sort_keys=True).encode("utf-8")
    table = table.replace_schema_metadata(base_meta)
    pq.write_table(table, str(out_path), compression="snappy")
    print(f"  Saved {row:,} rows → {out_path}", flush=True)


# ── Section 7: Adapter factory ────────────────────────────────────────────────

def _instantiate_adapter(
    model_name: str,
    context_len: int,
    device: str,
    num_samples: int,
    chronos_model: str,
    sundial_micro_batch: int,
    toto_micro_batch: int,
    flowstate_micro_batch: int,
    batch_size: int = 32,
):
    """Instantiate the adapter for a given model and context length."""
    adapter_cls = ADAPTER_CLASSES[model_name]
    if model_name == "chronos2":
        import torch as _torch
        _dtype = _torch.float16 if "cuda" in device else None
        return adapter_cls(device=device, num_samples=num_samples,
                           model_id=chronos_model, torch_dtype=_dtype)
    if model_name == "timesfm":
        return adapter_cls(
            context_len=context_len,
            pred_len=PRED_LEN,
            device=device,
            batch_size=batch_size,
        )
    if model_name == "moirai2":
        return adapter_cls(
            context_len=context_len,
            pred_len=PRED_LEN,
            device=device,
            predictor_batch_size=batch_size,
        )
    if model_name == "toto":
        return adapter_cls(device=device, num_samples=num_samples,
                           micro_batch_size=toto_micro_batch)
    if model_name == "lagllama":
        return adapter_cls(context_len=context_len, pred_len=PRED_LEN,
                           device=device, num_samples=num_samples,
                           batch_size=batch_size)
    if model_name == "sundial":
        return adapter_cls(
            device=device,
            num_samples=num_samples,
            micro_batch_size=sundial_micro_batch,
        )
    if model_name == "fincast":
        return adapter_cls(
            context_len=context_len,
            pred_len=PRED_LEN,
            device=device,
            batch_size=batch_size,
        )
    if model_name == "flowstate":
        return adapter_cls(
            context_len=context_len,
            pred_len=PRED_LEN,
            device=device,
            micro_batch_size=flowstate_micro_batch,
        )
    if model_name == "naive":
        return adapter_cls()
    raise ValueError(f"Unknown model: {model_name}")


# ── Section 8: Entry point ─────────────────────────────────────────────────────

def main() -> None:
    set_seed()

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, required=True,
                        help="Root directory of process_lob.py output.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/tsfm"),
                        help="Root directory for prediction outputs.")
    parser.add_argument("--models", nargs="+", default=list(ADAPTER_CLASSES.keys()),
                        choices=list(ADAPTER_CLASSES.keys()),
                        help="Models to run.")
    parser.add_argument("--signals", nargs="+", default=["mid", "ofi", "imb"],
                        choices=["mid", "ret", "mid_z", "spread", "ofi", "ofi_0", "imb", "imb_0", "price_impact"],
                        help="Input signals to test.")
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="Symbols to process (default: all in processed-dir).")
    parser.add_argument("--context-len", type=int, default=512, dest="context_len",
                        help="Single context window length (backwards-compat alias; use --context-lens for sweeps).")
    parser.add_argument("--context-lens", nargs="+", type=int, default=None, dest="context_lens",
                        help="Context window lengths to sweep (e.g. 64 128 256 512 1024). "
                             "Overrides --context-len when provided. Output path includes ctx{T}.")
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        dest="batch_size",
        help="Windows per inference step. Larger values improve GPU utilization for "
             "Chronos-2 (full batch per forward) and Moirai-2 (GluonTS predictor batch). "
             "Raise on T4/L4 if VRAM stays low; lower if you OOM.",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-samples", type=int, default=20, dest="num_samples",
                        help="Number of forecast samples for probabilistic models (Chronos, Toto, Lag-Llama, Sundial).")
    parser.add_argument(
        "--sundial-micro-batch",
        type=int,
        default=8,
        dest="sundial_micro_batch",
        metavar="N",
        help="Sundial only: sequences per generate() call (default 8, sized for L4 24GB bf16; lower for T4/CPU).",
    )
    parser.add_argument(
        "--toto-micro-batch",
        type=int,
        default=8,
        dest="toto_micro_batch",
        metavar="N",
        help="Toto only: sequences per forecast() call (default 8, sized for L4 24GB bf16; lower for T4/CPU).",
    )
    parser.add_argument(
        "--flowstate-micro-batch",
        type=int,
        default=4,
        dest="flowstate_micro_batch",
        metavar="N",
        help="FlowState only: sequences per forward (default 4, sized for L4 24GB at pred_len=1005; raise if VRAM headroom, lower if OOM).",
    )
    parser.add_argument("--chronos-model", type=str,
                        default=ChronosAdapter.DEFAULT_MODEL_ID, dest="chronos_model",
                        help="Chronos HuggingFace model ID (e.g. amazon/chronos-bolt-tiny).")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip (model, signal, symbol, ctx) if predictions.parquet already exists.")
    parser.add_argument(
        "--keep-last-days",
        type=int,
        default=None,
        metavar="N",
        dest="keep_last_days",
        help="Only use the last N unique trading days (slices skeleton + streams Parquet with mask).",
    )
    args = parser.parse_args()

    # --context-lens overrides --context-len; single value otherwise
    context_lens: list[int] = args.context_lens if args.context_lens is not None else [args.context_len]

    # Resolve symbols
    if args.symbols is None:
        args.symbols = sorted([d.name for d in args.processed_dir.iterdir() if d.is_dir()])
    print(f"Symbols:         {args.symbols}", flush=True)
    print(f"Models:          {args.models}", flush=True)
    print(f"Signals:         {args.signals}", flush=True)
    print(f"Context lengths: {context_lens}", flush=True)
    if args.keep_last_days is not None:
        print(f"Keep last days:  {args.keep_last_days}", flush=True)

    for model_name in args.models:
        print(f"\n{'='*60}", flush=True)
        print(f"Model: {model_name}", flush=True)
        print(f"{'='*60}", flush=True)

        # Instantiate adapter once per model; reinstantiate per context_len only for
        # models that bake context length into their architecture.
        # IMPORTANT: load each symbol's Parquet *before* loading the adapter. Heavy
        # stacks (e.g. Moirai/uni2ts + JAX) sit in RAM alongside the dataframe if the
        # model loads first, which can OOM during pq.read_table on Colab. Chronos is
        # lighter, so the same ordering hid the issue for chronos2.
        adapter = None
        prev_context_len: int | None = None

        for context_len in context_lens:
            print(f"\n  Context length: {context_len}", flush=True)

            for symbol in args.symbols:
                print(f"\n── {symbol} ──────────────────────────────────────", flush=True)

                if args.skip_existing:
                    skip_symbol = True
                    for signal_type in args.signals:
                        out_path = (
                            args.output_dir / model_name / signal_type / symbol
                            / f"ctx{context_len}" / "predictions.parquet"
                        )
                        if not out_path.exists():
                            skip_symbol = False
                            break
                    if skip_symbol:
                        print(
                            f"  SKIP {model_name}/{symbol}/ctx{context_len} (all signals exist)",
                            flush=True,
                        )
                        continue

                skeleton, gamma_thresholds = load_skeleton(
                    args.processed_dir, symbol, keep_last_days=args.keep_last_days
                )

                if adapter is None or (
                    model_name in CONTEXT_DEPENDENT_MODELS
                    and context_len != prev_context_len
                ):
                    print(f"\n  Loading adapter (context_len={context_len})...", flush=True)
                    adapter = _instantiate_adapter(
                        model_name, context_len,
                        device=args.device,
                        num_samples=args.num_samples,
                        chronos_model=args.chronos_model,
                        sundial_micro_batch=args.sundial_micro_batch,
                        toto_micro_batch=args.toto_micro_batch,
                        flowstate_micro_batch=args.flowstate_micro_batch,
                        batch_size=args.batch_size,
                    )
                    prev_context_len = context_len

                if model_name == "chronos2":
                    import torch as _torch
                    _chronos_dtype = _torch.float16 if "cuda" in args.device else None
                    torch_dtype_str = _torch_dtype_str(_chronos_dtype)
                else:
                    torch_dtype_str = "default"

                mid_raw = skeleton.mid_raw.astype(np.float64, copy=False)
                split_arr = skeleton.split
                date_arr = skeleton.date
                ts_event = skeleton.ts_event
                labels_arr = skeleton.labels

                for signal_type in args.signals:
                    out_path = (args.output_dir / model_name / signal_type / symbol
                                / f"ctx{context_len}" / "predictions.parquet")
                    if args.skip_existing and out_path.exists():
                        print(f"  SKIP {model_name}/{signal_type}/{symbol}/ctx{context_len} (exists)", flush=True)
                        continue

                    print(f"\n  Signal: {signal_type}", flush=True)

                    signal = load_signal_array(skeleton, signal_type)

                    # Determine thresholds
                    if signal_type == "mid":
                        thresholds = gamma_thresholds
                    else:
                        print("  Calibrating signal-domain thresholds from training data...",
                              flush=True)
                        thresholds = calibrate_signal_thresholds(
                            signal, split_arr, date_arr
                        )
                        print(f"  γ (h=10): {thresholds[10]:.6f}  "
                              f"γ (h=1000): {thresholds[1000]:.6f}", flush=True)

                    threshold_source = (
                        "stats.json:gamma_thresholds"
                        if signal_type == "mid"
                        else "calibrate_signal_thresholds"
                    )
                    run_experiment(
                        adapter=adapter,
                        model_name=model_name,
                        signal_type=signal_type,
                        symbol=symbol,
                        signal=signal,
                        mid_raw=mid_raw,
                        labels_arr=labels_arr,
                        ts_event_arr=ts_event,
                        date_arr=date_arr,
                        split_arr=split_arr,
                        thresholds=thresholds,
                        stride=args.stride,
                        T=context_len,
                        batch_size=args.batch_size,
                        output_dir=args.output_dir,
                        processed_dir=args.processed_dir,
                        num_samples=args.num_samples,
                        device=args.device,
                        torch_dtype_str=torch_dtype_str,
                        keep_last_days=args.keep_last_days,
                        threshold_source=threshold_source,
                    )

                    del signal
                    gc.collect()

                del skeleton
                gc.collect()


if __name__ == "__main__":
    main()
