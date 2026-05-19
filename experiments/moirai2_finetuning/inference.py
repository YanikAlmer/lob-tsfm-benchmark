"""Run inference with a LoRA-fine-tuned Moirai-2 on the test split.

Pipeline:
  1. Load the trained ``Moirai2Finetune`` LightningModule from checkpoint.
  2. ``merge_and_unload`` the LoRA adapters to recover a plain ``Moirai2Module``.
  3. Wrap the merged module in ``Moirai2Forecast`` so we can drive the
     standard GluonTS ``create_predictor`` path — this is the same predictor
     stack used by the zero-shot run in ``scripts/tsfm/run_tsfm.py``, so the
     comparison shares the entire inference machinery.
  4. Roll over the test-day windows of each symbol with the same stride as
     ``scripts/tsfm/run_tsfm.py`` / ``finetune_chronos2.py``.
  5. Calibrate mid_z signal-domain γ-thresholds on the training split (reuse
     ``calibrate_mid_z_thresholds`` from ``scripts/tsfm/finetune_chronos2.py``).
  6. Write predictions to ``results/tsfm/finetuned/moirai2_lora/mid/{SYMBOL}/
     predictions.parquet`` with the exact schema ``scripts/evaluate.py``
     expects.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data import SIGNAL_COL
from .thresholds import calibrate_mid_z_thresholds


# ── Constants (mirror finetune_chronos2.py exactly) ─────────────────────────
HORIZONS: list[int] = [10, 20, 50, 100, 1000]
SMOOTH_K: int = 5
MAX_HORIZON: int = max(HORIZONS)
PRED_LEN: int = MAX_HORIZON + SMOOTH_K
SEED: int = 42


# ── Provenance ───────────────────────────────────────────────────────────────

def _pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata
        return importlib.metadata.version(name)
    except Exception:
        return None


def _hf_revision(model_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha  # type: ignore[no-any-return]
    except Exception:
        return None


def build_run_metadata(
    *,
    base_model_id: str,
    symbol: str,
    context_len: int,
    stride: int,
    thresholds: dict[int, float],
    batch_size: int,
    device: str,
    processed_dir: Path,
    checkpoint_dir: Path,
    lora_r: int,
    lora_alpha: int,
    num_steps: int,
    lr: float,
    align_offset: int,
) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "model_name": "moirai2_lora",
        "model_id": base_model_id,
        "model_revision": _hf_revision(base_model_id),
        "model_variant": "moirai2_lora_ft",
        "signal": "mid_z",
        "symbol": symbol,
        "context_len": int(context_len),
        "pred_len": int(PRED_LEN),
        "smooth_k": int(SMOOTH_K),
        "stride": int(stride),
        "horizons": list(HORIZONS),
        "num_samples": 1,
        "torch_dtype": "default",
        "batch_size": int(batch_size),
        "device": str(device),
        "keep_last_days": None,
        "gamma_thresholds": {str(h): float(thresholds[h]) for h in sorted(thresholds)},
        "threshold_source": "calibrate_mid_z_thresholds",
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "num_steps": int(num_steps),
        "lr": float(lr),
        "checkpoint_path": str(Path(checkpoint_dir).resolve()),
        "align_offset": int(align_offset),
        "python_version": platform.python_version(),
        "package_versions": {
            n: _pkg_version(n)
            for n in ("uni2ts", "peft", "lightning", "torch", "gluonts")
        },
        "seed": int(SEED),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "processed_dir": str(Path(processed_dir).resolve()),
        "side_experiment_note": (
            "Homemade LoRA recipe — uni2ts does not ship Moirai-2 fine-tuning "
            "(see issue #231). Results are exploratory."
        ),
    }


# ── Predictor construction ─────────────────────────────────────────────────

def build_forecast_predictor(
    merged_base_module: torch.nn.Module,
    context_len: int,
    device: str,
):
    """Wrap a merged Moirai2Module in Moirai2Forecast and return the GluonTS
    predictor. Mirrors the construction in ``scripts/tsfm/run_tsfm.py``'s
    ``MoiraiAdapter``.
    """
    from uni2ts.model.moirai2 import Moirai2Forecast

    forecast = Moirai2Forecast(
        prediction_length=PRED_LEN,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        context_length=context_len,
        module=merged_base_module,
    )
    forecast.eval()
    if "cuda" in device and torch.cuda.is_available():
        forecast.module = forecast.module.to(torch.device(device))
    try:
        predictor = forecast.create_predictor(batch_size=16, device=device)
    except TypeError:
        predictor = forecast.create_predictor(batch_size=16)
    return predictor


def _predict_batch(predictor, contexts: list[np.ndarray]) -> np.ndarray:
    """Returns ``[B, PRED_LEN]`` mean-of-quantile predictions for a batch of
    1-D context windows. Identical to ``MoiraiAdapter.predict_batch`` in
    ``scripts/tsfm/run_tsfm.py``.
    """
    from gluonts.dataset.common import ListDataset

    dataset = ListDataset(
        [
            {"target": c.astype(np.float32), "start": pd.Period("2024-01-01", freq="T")}
            for c in contexts
        ],
        freq="T",
    )
    forecasts = list(predictor.predict(dataset))
    return np.array([f.mean for f in forecasts], dtype=np.float32)[:, :PRED_LEN]


# ── Main entry: run_inference_for_symbol ────────────────────────────────────

def run_inference_for_symbol(
    *,
    merged_base_module: torch.nn.Module,
    processed_dir: Path,
    symbol: str,
    output_dir: Path,
    checkpoint_dir: Path,
    context_len: int,
    stride: int,
    batch_size: int,
    device: str,
    base_model_id: str,
    lora_r: int,
    lora_alpha: int,
    num_steps: int,
    lr: float,
    align_offset: int,
    skip_existing: bool = False,
) -> None:
    """Run inference on the test split and write the predictions parquet."""
    out_path = (
        Path(output_dir) / "moirai2_lora" / "mid" / symbol / "predictions.parquet"
    )
    if skip_existing and out_path.exists():
        print(f"  SKIP {symbol}: predictions already exist at {out_path}", flush=True)
        return

    parquet_path = Path(processed_dir) / symbol / "features_labels.parquet"
    needed_cols = [
        "ts_event",
        "mid_raw",
        SIGNAL_COL,
        "split",
        "date",
    ] + [f"label_{h}" for h in HORIZONS]
    print(f"  Reading {parquet_path.name} ({len(needed_cols)} cols) …", flush=True)
    df = pd.read_parquet(parquet_path, columns=needed_cols)

    mid_raw = df["mid_raw"].values.astype(np.float64)
    mid_z = df[SIGNAL_COL].values.astype(np.float32)
    split_arr = df["split"].values
    date_arr = df["date"].values
    ts_event = df["ts_event"].values
    labels_arr = df[[f"label_{h}" for h in HORIZONS]].values.astype(np.int8)
    label_1000 = labels_arr[:, HORIZONS.index(1000)]

    print("  Calibrating mid_z thresholds on training split …", flush=True)
    signal_thresholds = calibrate_mid_z_thresholds(mid_z, split_arr, date_arr)
    for h in HORIZONS:
        print(f"    h={h:>4d}: γ_z={signal_thresholds[h]:.6f}", flush=True)

    # Build test windows (stride-sampled per day, label_1000 != -1).
    contexts: list[np.ndarray] = []
    sig_vals: list[float] = []
    global_indices: list[int] = []
    for date in sorted(np.unique(date_arr)):
        day_mask = date_arr == date
        day_idx = np.where(day_mask)[0]
        if len(day_idx) == 0 or split_arr[day_idx[0]] != "test":
            continue
        for local_i, global_t in enumerate(day_idx):
            if local_i < context_len:
                continue
            if label_1000[global_t] == -1:
                continue
            if (local_i - context_len) % stride != 0:
                continue
            global_indices.append(int(global_t))
            contexts.append(mid_z[global_t - context_len : global_t])
            sig_vals.append(float(mid_z[global_t]))

    n_windows = len(global_indices)
    print(f"  {n_windows} test windows to predict", flush=True)
    if n_windows == 0:
        return

    global_indices_arr = np.array(global_indices, dtype=np.int64)
    sig_at_t = np.array(sig_vals, dtype=np.float32)

    # Build the GluonTS predictor exactly once (re-creating per batch is wasteful).
    predictor = build_forecast_predictor(merged_base_module, context_len, device)

    n_rows = n_windows * len(HORIZONS)
    ts_out = np.empty(n_rows, dtype="datetime64[ns]")
    horizon_out = np.empty(n_rows, dtype=np.int16)
    true_out = np.empty(n_rows, dtype=np.int8)
    pred_out = np.empty(n_rows, dtype=np.int8)
    ret_out = np.empty(n_rows, dtype=np.float32)
    pred_smooth_out = np.empty(n_rows, dtype=np.float64)
    actual_smooth_out = np.empty(n_rows, dtype=np.float64)
    date_out = np.empty(n_rows, dtype=object)

    row = 0
    n_batches = (n_windows + batch_size - 1) // batch_size
    t0 = time.time()
    for b_idx in range(n_batches):
        bs = b_idx * batch_size
        be = min(bs + batch_size, n_windows)
        batch_global = global_indices_arr[bs:be]
        batch_ctxs = contexts[bs:be]
        batch_sig_t = sig_at_t[bs:be]

        pred_seqs = _predict_batch(predictor, batch_ctxs)  # (B, PRED_LEN)
        B = len(batch_global)
        for h_idx, h in enumerate(HORIZONS):
            lo = row + h_idx * B
            hi = lo + B
            ts_out[lo:hi] = ts_event[batch_global]
            horizon_out[lo:hi] = h
            true_out[lo:hi] = labels_arr[batch_global, h_idx]
            smooth = pred_seqs[:, h - SMOOTH_K - 1 : h + SMOOTH_K].mean(axis=1)
            pred_change = smooth - batch_sig_t
            gamma = signal_thresholds[h]
            pred_class = np.where(
                pred_change < -gamma, np.int8(0),
                np.where(pred_change > gamma, np.int8(2), np.int8(1)),
            )
            pred_out[lo:hi] = pred_class
            ret_out[lo:hi] = pred_change.astype(np.float32)
            pred_smooth_out[lo:hi] = smooth
            actual_smooth_out[lo:hi] = np.array([
                mid_raw[g + h - SMOOTH_K : g + h + SMOOTH_K + 1].mean()
                for g in batch_global
            ])
            date_out[lo:hi] = date_arr[batch_global]

        row += len(HORIZONS) * B
        elapsed = time.time() - t0
        rate = (b_idx + 1) / elapsed if elapsed > 0 else 0
        eta = (n_batches - b_idx - 1) / rate if rate > 0 else 0
        print(
            f"  [{b_idx+1}/{n_batches}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s",
            end="\r",
            flush=True,
        )
    print(flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sort_order = np.argsort(ts_out[:row], kind="stable")
    table = pa.table(
        {
            "ts_event":          pa.array(ts_out[:row][sort_order]),
            "horizon":           pa.array(horizon_out[:row][sort_order]),
            "true_label":        pa.array(true_out[:row][sort_order]),
            "pred_class":        pa.array(pred_out[:row][sort_order]),
            "pred_return":       pa.array(ret_out[:row][sort_order]),
            "pred_mid_smooth":   pa.array(pred_smooth_out[:row][sort_order]),
            "actual_mid_smooth": pa.array(actual_smooth_out[:row][sort_order]),
            "date":              pa.array(date_out[:row][sort_order]),
        }
    )
    meta = dict(table.schema.metadata or {})
    meta[b"tsfm_run"] = json.dumps(
        build_run_metadata(
            base_model_id=base_model_id,
            symbol=symbol,
            context_len=context_len,
            stride=stride,
            thresholds=signal_thresholds,
            batch_size=batch_size,
            device=device,
            processed_dir=processed_dir,
            checkpoint_dir=checkpoint_dir,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            num_steps=num_steps,
            lr=lr,
            align_offset=align_offset,
        ),
        sort_keys=True,
    ).encode("utf-8")
    table = table.replace_schema_metadata(meta)
    pq.write_table(table, str(out_path), compression="snappy")
    print(f"  Saved {row:,} rows -> {out_path}", flush=True)
