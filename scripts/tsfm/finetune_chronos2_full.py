#!/usr/bin/env python3
"""
finetune_chronos2_full.py — Vanilla full fine-tuning for Chronos-2 on LOB mid-price data.

Fine-tunes all Chronos-2 parameters (finetune_mode=\"full\") on the training split,
validates on the validation split, and runs inference on the test split. Predictions
match run_tsfm.py schema for unified evaluation.

For LoRA, use sibling script finetune_chronos2.py. Moirai-2 FT is intentionally skipped.

Requires: pip install 'chronos-forecasting[training]>=2.2'

Usage (from project root):
  python scripts/tsfm/finetune_chronos2_full.py \\
    --processed-dir "/path/to/processed" \\
    --output-dir    "results/tsfm/finetuned" \\
    --symbols       NVDA \\
    --context-len   512 \\
    --num-steps     1000 \\
    --batch-size    16 \\
    --lr            5e-6 \\
    --device        cuda

Scope: Chronos-2 full FT, per-symbol on rolling z-scored mid (`mid`).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HORIZONS: list[int] = [10, 20, 50, 100, 1000]
SMOOTH_K: int = 5
MAX_HORIZON: int = max(HORIZONS)
PRED_LEN: int = MAX_HORIZON + SMOOTH_K
SEED: int = 42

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
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id).sha  # type: ignore[no-any-return]
    except Exception:
        return None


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


def build_run_metadata_chronos2_full_ft(
    *,
    base_model_id: str,
    symbol: str,
    context_len: int,
    stride: int,
    horizons: list[int],
    thresholds: dict[int, float],
    threshold_source: str,
    num_samples: int,
    batch_size: int,
    device: str,
    processed_dir: Path,
    num_steps: int,
    lr: float,
    checkpoint_dir: Path | None,
) -> dict[str, Any]:
    gamma_thresholds = {str(h): float(thresholds[h]) for h in sorted(thresholds.keys())}
    return {
        "schema_version": "1",
        "model_name": "chronos2_full_ft",
        "model_id": base_model_id,
        "model_revision": _hf_revision(base_model_id),
        "model_variant": "chronos2_full_ft",
        "signal": "mid_z",
        "symbol": symbol,
        "context_len": int(context_len),
        "pred_len": int(PRED_LEN),
        "smooth_k": int(SMOOTH_K),
        "stride": int(stride),
        "horizons": list(horizons),
        "num_samples": int(num_samples),
        "torch_dtype": "default",
        "batch_size": int(batch_size),
        "device": str(device),
        "keep_last_days": None,
        "gamma_thresholds": gamma_thresholds,
        "threshold_source": threshold_source,
        "num_steps": int(num_steps),
        "lr": float(lr),
        "checkpoint_path": str(checkpoint_dir.resolve()) if checkpoint_dir is not None else None,
        "python_version": platform.python_version(),
        "package_versions": _collect_package_versions(),
        "cuda_device_name": _cuda_device_name(),
        "seed": int(SEED),
        "git_commit": _git_commit(),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "processed_dir": str(processed_dir.resolve()),
    }


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def prepare_training_data(
    processed_dir: Path,
    symbol: str,
    split: str = "train",
) -> list[np.ndarray]:
    parquet_path = processed_dir / symbol / "features_labels.parquet"
    df = pd.read_parquet(parquet_path, columns=["ts_event", "mid", "split", "date"])
    df = df[df["split"] == split]

    series: list[np.ndarray] = []
    for _, day_df in df.groupby("date", sort=True):
        day_df = day_df.sort_values("ts_event")
        if len(day_df) < PRED_LEN + 100:
            continue
        series.append(day_df["mid"].to_numpy(dtype=np.float32))
    return series


def finetune_chronos2_full(
    train_series: list[np.ndarray],
    val_series: list[np.ndarray] | None,
    output_path: Path,
    context_len: int = 512,
    pred_len: int = PRED_LEN,
    num_steps: int = 1000,
    batch_size: int = 16,
    lr: float = 5e-6,
    device: str = "cuda",
    model_id: str = "amazon/chronos-2",
) -> "Chronos2Pipeline":
    """Fine-tune Chronos-2 with finetune_mode=full."""
    from chronos import Chronos2Pipeline

    print(f"  Loading base model: {model_id}", flush=True)
    pipeline = Chronos2Pipeline.from_pretrained(
        model_id,
        device_map=device,
    )

    print(f"  Starting full fine-tuning (steps={num_steps}, batch={batch_size}, lr={lr})",
          flush=True)

    fit_kwargs: dict[str, Any] = dict(
        prediction_length=pred_len,
        context_length=context_len,
        finetune_mode="full",
        learning_rate=lr,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=str(output_path),
    )
    if val_series:
        # Upstream chronos-forecasting sets load_best_model_at_end=True and
        # metric_for_best_model="eval_loss" when validation_inputs is provided,
        # so the returned weights are the lowest-eval-loss step, not last-step.
        fit_kwargs["validation_inputs"] = val_series

    pipeline = pipeline.fit(train_series, **fit_kwargs)

    print(f"  Fine-tuned model saved to {output_path}", flush=True)
    return pipeline


def calibrate_mid_z_thresholds(
    mid_z: np.ndarray,
    split_arr: np.ndarray,
    date_arr: np.ndarray,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
    subsample: int = 100,
) -> dict[int, float]:
    all_changes: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    for date in np.unique(date_arr):
        day_mask = (date_arr == date) & (split_arr == "train")
        if not day_mask.any():
            continue
        day_idx = np.where(day_mask)[0]
        if len(day_idx) < MAX_HORIZON + k + 1:
            continue
        day_signal = mid_z[day_idx]
        day_cs = np.cumsum(day_signal.astype(np.float64))
        n = len(day_signal)
        for h in horizons:
            valid_t = np.arange(k, n - h - k, subsample)
            if len(valid_t) == 0:
                continue
            fwd_far = day_cs[valid_t + h + k]
            fwd_near = day_cs[valid_t + h - k - 1]
            smooth_h = (fwd_far - fwd_near) / (2 * k + 1)
            delta = (smooth_h - day_signal[valid_t]).astype(np.float32)
            all_changes[h].append(delta[np.isfinite(delta)])

    thresholds: dict[int, float] = {}
    for h in horizons:
        combined = np.concatenate(all_changes[h]) if all_changes[h] else np.array([0.0])
        if len(combined) < 2:
            thresholds[h] = 0.0
            continue
        q33 = float(np.percentile(combined, 100.0 / 3))
        q67 = float(np.percentile(combined, 200.0 / 3))
        thresholds[h] = (abs(q33) + q67) / 2.0
    return thresholds


def run_finetuned_inference(
    pipeline,
    processed_dir: Path,
    symbol: str,
    output_dir: Path,
    context_len: int,
    stride: int,
    batch_size: int,
    num_samples: int = 20,
    skip_existing: bool = False,
    base_model_id: str = "amazon/chronos-2",
    checkpoint_dir: Path | None = None,
    num_steps: int = 1000,
    lr: float = 5e-6,
    device: str = "cpu",
) -> None:
    out_check = output_dir / "chronos2_full_ft" / "mid" / symbol / "predictions.parquet"
    if skip_existing and out_check.exists():
        print(f"  SKIP {symbol}: predictions already exist at {out_check}", flush=True)
        return

    parquet_path = processed_dir / symbol / "features_labels.parquet"
    stats_path = processed_dir / symbol / "stats.json"

    needed_cols = ["ts_event", "mid_raw", "mid", "split", "date"] + [
        f"label_{h}" for h in HORIZONS
    ]
    df = pd.read_parquet(parquet_path, columns=needed_cols)
    with open(stats_path) as f:
        stats = json.load(f)
    raw_gamma_thresholds = {int(k): float(v) for k, v in stats["gamma_thresholds"].items()}

    mid_raw = df["mid_raw"].values.astype(np.float64)
    mid_z = df["mid"].values.astype(np.float32)
    split_arr = df["split"].values
    date_arr = df["date"].values
    ts_event = df["ts_event"].values
    labels_arr = df[[f"label_{h}" for h in HORIZONS]].values.astype(np.int8)
    label_1000 = labels_arr[:, HORIZONS.index(1000)]

    print("  Calibrating mid_z thresholds on training split...", flush=True)
    signal_thresholds = calibrate_mid_z_thresholds(mid_z, split_arr, date_arr)
    for h in HORIZONS:
        print(f"    h={h:>4d}: γ_z={signal_thresholds[h]:.6f}  γ_raw={raw_gamma_thresholds[h]:.6e}",
              flush=True)

    global_indices = []
    contexts = []
    sig_vals = []
    mid_vals = []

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
            global_indices.append(global_t)
            contexts.append(mid_z[global_t - context_len: global_t])
            sig_vals.append(float(mid_z[global_t]))
            mid_vals.append(float(mid_raw[global_t]))

    n_windows = len(global_indices)
    print(f"  {n_windows} test windows to predict", flush=True)
    if n_windows == 0:
        return

    global_indices = np.array(global_indices, dtype=np.int64)
    sig_at_t = np.array(sig_vals, dtype=np.float32)

    import torch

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
        batch_global = global_indices[bs:be]
        batch_ctxs = contexts[bs:be]
        batch_sig_t = sig_at_t[bs:be]

        tensors = [torch.from_numpy(c.copy()) for c in batch_ctxs]
        with torch.no_grad():
            _, mean_list = pipeline.predict_quantiles(
                tensors, prediction_length=PRED_LEN
            )
        pred_seqs = np.stack(
            [np.asarray(m.cpu().numpy()).reshape(-1, PRED_LEN)[0] for m in mean_list],
            axis=0,
        ).astype(np.float32)

        B = len(batch_global)
        for h_idx, h in enumerate(HORIZONS):
            lo = row + h_idx * B
            hi = lo + B
            ts_out[lo:hi] = ts_event[batch_global]
            horizon_out[lo:hi] = h
            true_out[lo:hi] = labels_arr[batch_global, h_idx]

            win_lo = h - SMOOTH_K - 1
            win_hi = h + SMOOTH_K
            smooth = pred_seqs[:, win_lo:win_hi].mean(axis=1)
            pred_change = smooth - batch_sig_t
            gamma = signal_thresholds[h]
            pred_class = np.where(
                pred_change < -gamma, np.int8(0),
                np.where(pred_change > gamma, np.int8(2), np.int8(1)),
            )
            pred_out[lo:hi] = pred_class
            ret_out[lo:hi] = pred_change.astype(np.float32)
            pred_smooth_out[lo:hi] = smooth
            actual_smooth = np.array([
                mid_raw[g + h - SMOOTH_K: g + h + SMOOTH_K + 1].mean()
                for g in batch_global
            ])
            actual_smooth_out[lo:hi] = actual_smooth
            date_out[lo:hi] = date_arr[batch_global]

        row += len(HORIZONS) * B
        elapsed = time.time() - t0
        rate = (b_idx + 1) / elapsed if elapsed > 0 else 0
        eta = (n_batches - b_idx - 1) / rate if rate > 0 else 0
        print(f"  [{b_idx+1}/{n_batches}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s",
              end="\r", flush=True)

    print(flush=True)

    out_dir = output_dir / "chronos2_full_ft" / "mid" / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "predictions.parquet"

    sort_order = np.argsort(ts_out[:row], kind="stable")
    table = pa.table({
        "ts_event":         pa.array(ts_out[:row][sort_order]),
        "horizon":          pa.array(horizon_out[:row][sort_order]),
        "true_label":       pa.array(true_out[:row][sort_order]),
        "pred_class":       pa.array(pred_out[:row][sort_order]),
        "pred_return":      pa.array(ret_out[:row][sort_order]),
        "pred_mid_smooth":  pa.array(pred_smooth_out[:row][sort_order]),
        "actual_mid_smooth": pa.array(actual_smooth_out[:row][sort_order]),
        "date":             pa.array(date_out[:row][sort_order]),
    })
    provenance = build_run_metadata_chronos2_full_ft(
        base_model_id=base_model_id,
        symbol=symbol,
        context_len=context_len,
        stride=stride,
        horizons=list(HORIZONS),
        thresholds=signal_thresholds,
        threshold_source="calibrate_mid_z_thresholds",
        num_samples=1,
        batch_size=batch_size,
        device=device,
        processed_dir=processed_dir,
        num_steps=num_steps,
        lr=lr,
        checkpoint_dir=checkpoint_dir,
    )
    base_meta = dict(table.schema.metadata or {})
    base_meta[b"tsfm_run"] = json.dumps(provenance, sort_keys=True).encode("utf-8")
    table = table.replace_schema_metadata(base_meta)
    pq.write_table(table, str(out_path), compression="snappy")
    print(f"  Saved {row:,} rows -> {out_path}", flush=True)


def main() -> None:
    set_seed()

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--processed-dir", type=Path, required=True,
                        help="Root directory of process_lob.py output.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/tsfm/finetuned"),
                        help="Root directory for fine-tuned outputs.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/tsfm/ft_checkpoints"),
                        help="Directory to save fine-tuned checkpoints.")
    parser.add_argument("--symbols", nargs="+", default=["NVDA"],
                        help="Symbols to fine-tune on (default: NVDA for prototype).")
    parser.add_argument("--model-id", type=str, default="amazon/chronos-2",
                        help="HuggingFace model ID for base Chronos-2.")
    parser.add_argument("--context-len", type=int, default=512, dest="context_len")
    parser.add_argument("--num-steps", type=int, default=1000, dest="num_steps")
    parser.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=20, dest="num_samples")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-finetune", action="store_true", dest="skip_finetune",
                        help="Skip fine-tuning, only run inference (requires existing checkpoint).")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip inference if predictions.parquet already exists for a symbol.")
    args = parser.parse_args()

    for symbol in args.symbols:
        print(f"\n{'='*60}")
        print(f"Symbol: {symbol}")
        print(f"{'='*60}")

        ckpt_dir = args.checkpoint_dir / f"chronos2_full_{symbol}"
        ckpt_load_dir = ckpt_dir / "finetuned-ckpt"

        checkpoint_exists = ckpt_load_dir.exists() and any(ckpt_load_dir.iterdir())

        if not args.skip_finetune and not checkpoint_exists:
            print("\nPreparing training data...", flush=True)
            train_series = prepare_training_data(args.processed_dir, symbol, "train")
            train_lens = [len(s) for s in train_series]
            print(f"  Train: {len(train_series)} days, "
                  f"{sum(train_lens):,} total events "
                  f"(min={min(train_lens) if train_lens else 0:,}, "
                  f"max={max(train_lens) if train_lens else 0:,})", flush=True)

            val_series = prepare_training_data(args.processed_dir, symbol, "val")
            val_lens = [len(s) for s in val_series]
            print(f"  Val:   {len(val_series)} days, "
                  f"{sum(val_lens):,} total events", flush=True)

            pipeline = finetune_chronos2_full(
                train_series=train_series,
                val_series=val_series if val_series else None,
                output_path=ckpt_dir,
                context_len=args.context_len,
                num_steps=args.num_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                model_id=args.model_id,
            )
        else:
            from chronos import Chronos2Pipeline
            reason = "--skip-finetune" if args.skip_finetune else "existing checkpoint on disk"
            print(f"\nLoading fine-tuned model from {ckpt_load_dir} ({reason})...", flush=True)
            pipeline = Chronos2Pipeline.from_pretrained(
                str(ckpt_load_dir), device_map=args.device,
            )

        print("\nRunning inference on test set...", flush=True)
        run_finetuned_inference(
            pipeline=pipeline,
            processed_dir=args.processed_dir,
            symbol=symbol,
            output_dir=args.output_dir,
            context_len=args.context_len,
            stride=args.stride,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            skip_existing=args.skip_existing,
            base_model_id=args.model_id,
            checkpoint_dir=ckpt_load_dir,
            num_steps=args.num_steps,
            lr=args.lr,
            device=args.device,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
