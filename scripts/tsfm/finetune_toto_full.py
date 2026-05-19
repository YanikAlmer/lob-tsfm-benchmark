#!/usr/bin/env python3
"""
finetune_toto_full.py — Vanilla full fine-tuning for Datadog Toto 1.0 on LOB mid-price data.

Fine-tunes all parameters of ``Datadog/Toto-Open-Base-1.0`` (151M params) on the
training split via the upstream Lightning trainer in ``toto.scripts.finetune_toto``,
then runs inference on the test split. Predictions match ``run_tsfm.py`` schema for
unified evaluation alongside the Chronos-2 and TimesFM full-FT pipelines.

Toto upstream ships **only full FT via PyTorch Lightning** — no LoRA recipe is
available, and we do not patch one in. For symmetric LoRA experiments, see
``scripts/tsfm/finetune_chronos2.py`` (Chronos-2 LoRA) or
``scripts/tsfm/finetune_timesfm.py`` (TimesFM LoRA via PEFT).

Reload caveats:
- ``--skip-finetune`` calls ``load_finetuned_toto(model_id, ckpt_path, map_location)``,
  which internally re-downloads the base ``Toto-Open-Base-1.0`` weights and merges the
  Lightning ``state_dict`` on top. Requires network access.
- The Lightning trainer writes a dynamically-named ``best-{step}-{val_loss}.ckpt``;
  we copy it to ``{ckpt_dir}/finetuned-ckpt/best.ckpt`` and record the original path
  in ``BEST_CKPT.txt`` so reload is deterministic.

Requires: pip install toto-ts lightning datasets pyarrow
  (toto-ts is at PyPI 0.2.x — do NOT pin >=1.0; "1.0" is the *model* version, not the package's.
   toto-ts will pin torch==2.7.0, numpy==1.26.4, pandas==2.2.3; on Colab uninstall torchvision/
   torchaudio after install and restart the kernel.)

Usage (from project root):
  python scripts/tsfm/finetune_toto_full.py \\
    --processed-dir "/path/to/processed" \\
    --output-dir    "results/tsfm/finetuned" \\
    --symbols       NVDA AMZN ARM DDOG TEAM SNPS \\
    --context-len   512 \\
    --num-steps     1000 \\
    --batch-size    16 \\
    --micro-batch-size 4 \\
    --gradient-accumulation-steps 4 \\
    --lr            5e-6 \\
    --device        cuda

Scope: Toto 1.0 full FT, per-symbol on rolling z-scored mid (``mid``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import shutil
import subprocess
import time
from contextlib import nullcontext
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

PATCH_SIZE: int = 64  # Toto upstream default; context_factor = context_len / patch_size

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
        "lightning",
    )
    return {n: _pkg_version(n) for n in names}


def build_run_metadata_toto_full_ft(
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
    micro_batch_size: int,
    grad_accum_steps: int,
    device: str,
    processed_dir: Path,
    num_steps: int,
    lr: float,
    checkpoint_dir: Path | None,
) -> dict[str, Any]:
    gamma_thresholds = {str(h): float(thresholds[h]) for h in sorted(thresholds.keys())}
    return {
        "schema_version": "1",
        "model_name": "toto_full_ft",
        "model_id": base_model_id,
        "model_revision": _hf_revision(base_model_id),
        "model_variant": "toto_full_ft",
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
        "micro_batch_size": int(micro_batch_size),
        "gradient_accumulation_steps": int(grad_accum_steps),
        "patch_size": int(PATCH_SIZE),
        "context_factor": int(max(1, context_len // PATCH_SIZE)),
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
    try:
        from lightning.pytorch import seed_everything
        seed_everything(seed, workers=True)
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


def _to_hf_dataset(series_list: list[np.ndarray], freq_seconds: int = 1):
    """Convert per-day np.ndarrays into a HuggingFace Dataset for Toto's FinetuneDataModule.

    Uses a generator to avoid materializing all series at once (NVDA can have ~80 days
    of ~50k events each). Timestamps are synthetic — ordering is preserved by the
    upstream sort in ``prepare_training_data``.

    ``timestamp`` quirks worth knowing (the hard-won parts of the contract):
    - Upstream ``_assert_fev_compatible`` checks ``len(target) == len(timestamp) == T``,
      so the timestamp column must be length T (the series length) — not a scalar.
    - Upstream ``transform_fev_dataset`` then maps ``"freq" =
      pd.infer_freq(pd.to_datetime(item["timestamp"]))`` — i.e. it OVERWRITES any
      ``freq`` we set and infers it from the consecutive deltas. Identical timestamps
      yield freq=None, which then trips gluonts's pydantic validation. So timestamps
      must actually be evenly spaced and distinct.
    - Upstream then takes ``timestamp[0]`` as ``start`` and gluonts calls
      ``pd.Period(start, freq)``; the value must be a date-parseable string (raw int64
      nanoseconds overflow as a year integer).

    The ``feat_dynamic_real`` column is a placeholder of zeros at the same time length as
    ``target``. Toto's ``transform_fev_dataset`` runs the exogenous-feature map
    unconditionally (even with ``add_exogenous_features=False``), so we must supply it —
    but ``add_exogenous_features=False`` in the model config prevents the values from
    actually being consumed during training.
    """
    import datasets as hfds

    base = pd.Timestamp("2020-01-01")

    def _gen():
        for i, s in enumerate(series_list):
            T = len(s)
            day_start = base + pd.Timedelta(days=i)
            # T distinct, evenly-spaced timestamps so pd.infer_freq returns "1S"/"1s".
            ts_strs = (
                pd.date_range(day_start, periods=T, freq=f"{freq_seconds}s")
                .strftime("%Y-%m-%d %H:%M:%S")
                .tolist()
            )
            zeros = np.zeros(T, dtype=np.float32)
            yield {
                "item_id": f"day_{i:04d}",
                "timestamp": ts_strs,
                "target": s.astype(np.float32).tolist(),
                "feat_dynamic_real": zeros.tolist(),
            }

    # Explicit features: large_string uses 64-bit offsets, avoiding the 2 GB-per-column
    # cap that plain `list<string>` hits on symbols with >100M total events (AMZN, NVDA).
    features = hfds.Features({
        "item_id": hfds.Value("string"),
        "timestamp": hfds.Sequence(hfds.Value("large_string")),
        "target": hfds.Sequence(hfds.Value("float32")),
        "feat_dynamic_real": hfds.Sequence(hfds.Value("float32")),
    })

    # writer_batch_size=1 flushes each day (one HF example) individually, so Arrow's
    # per-batch combine_chunks() never operates on the whole dataset. Without this, HF
    # buffers all ~76 days and combines them in one shot at finalize() — which both
    # overflows list<string> offsets on mid-size symbols and OOM-kills the process on
    # NVDA (326M events, ~18 GB transient peak vs Colab's ~12 GB host RAM).
    #
    # A fresh per-call cache_dir keeps the dataset disk-backed (memory-mapped, not
    # RAM-resident) and sidesteps the fragile generator-closure cache key — stale
    # caches previously fed prior-shape rows to downstream code.
    import tempfile
    import uuid
    cache_dir = Path(tempfile.gettempdir()) / f"toto_ft_hfds_{uuid.uuid4().hex[:12]}"
    return hfds.Dataset.from_generator(
        _gen, features=features, writer_batch_size=1, cache_dir=str(cache_dir),
    )


def _build_toto_config(
    *,
    model_id: str,
    context_len: int,
    num_steps: int,
    lr: float,
    micro_batch_size: int,
    grad_accum_steps: int,
    val_check_interval: int,
    num_workers: int,
    ckpt_dir: Path,
    log_dir: Path,
    symbol: str,
) -> dict[str, Any]:
    """Build the Lightning config dict consumed by toto.scripts.finetune_toto."""
    context_factor = max(1, context_len // PATCH_SIZE)
    return {
        "seed": SEED,
        "pretrained_model": model_id,
        "model": {
            "val_prediction_len": PRED_LEN,
            "lr": lr,
            "min_lr": lr / 5.0,
            "warmup_steps": max(50, num_steps // 10),
            "stable_steps": int(num_steps * 0.7),
            "decay_steps": int(num_steps * 0.2),
        },
        "data": {
            "context_factor": context_factor,
            "train_batch_size": micro_batch_size,
            "val_batch_size": 1,
            "num_workers": num_workers,
            "num_train_samples": 64,
            "add_exogenous_features": False,
            "prediction_horizon": PRED_LEN,
            # Upstream get_datamodule does int(dcfg.get("max_rows", DEFAULT)) which crashes on
            # explicit None — pass a large int instead. ~80 days per symbol → 1M is plenty.
            "max_rows": 1_000_000,
        },
        "trainer": {
            "max_steps": num_steps,
            "log_every_n_steps": 10,
            "num_sanity_val_steps": 0,
            "enable_progress_bar": True,
            "refresh_rate": 10,
            "val_check_interval": val_check_interval,
            "accumulate_grad_batches": grad_accum_steps,
            "precision": "bf16-mixed",
            "gradient_clip_val": 1.0,
        },
        "checkpoint": {
            "dirpath": str(ckpt_dir),
            "filename": "best-{step:06d}-{val_loss:.4f}",
            "monitor": "val_loss",
            "mode": "min",
            "save_top_k": 1,
        },
        "logging": {"save_dir": str(log_dir), "name": f"toto_full_{symbol}"},
    }


def finetune_toto_full(
    train_series: list[np.ndarray],
    output_path: Path,
    symbol: str,
    context_len: int = 512,
    num_steps: int = 1000,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 5e-6,
    val_check_interval: int = 200,
    num_workers: int = 0,
    model_id: str = "Datadog/Toto-Open-Base-1.0",
) -> str:
    """Run Lightning-based full fine-tuning. Returns the stable best-ckpt path."""
    from toto.scripts.finetune_toto import (
        init_lightning,
        get_datamodule,
        train,
    )

    ckpt_dir = output_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ckpt_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    cfg = _build_toto_config(
        model_id=model_id,
        context_len=context_len,
        num_steps=num_steps,
        lr=lr,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        val_check_interval=val_check_interval,
        num_workers=num_workers,
        ckpt_dir=ckpt_dir,
        log_dir=log_dir,
        symbol=symbol,
    )

    print(
        f"  Starting full fine-tuning "
        f"(steps={num_steps}, micro_batch={micro_batch_size}, accum={grad_accum_steps}, "
        f"effective_batch={micro_batch_size * grad_accum_steps}, lr={lr}, "
        f"ctx={context_len}, patch={PATCH_SIZE}, context_factor={cfg['data']['context_factor']})",
        flush=True,
    )

    print("  Building HuggingFace Dataset from per-day mid_z series...", flush=True)
    dataset = _to_hf_dataset(train_series)

    # Toto's transform_fev_dataset calls t_fns[i](item[target]) and then ensure_variate_first
    # on the result. Our HF Dataset stores `target` as a Python list (Arrow ListArray),
    # but ensure_variate_first requires np.ndarray / torch.Tensor — so the transform must
    # do the list → ndarray conversion. Same applies for the placeholder feat_dynamic_real.
    # The exogenous map at toto/data/util/helpers.py:225 runs unconditionally; an empty
    # ev_fields list crashes np.concatenate, so we always supply exactly one placeholder.
    def _to_array(x):
        return np.asarray(x, dtype=np.float32)

    custom_dataset = {
        "dataset": dataset,
        "target_fields": ["target"],
        "target_transform_fns": [_to_array],
        "ev_fields": ["feat_dynamic_real"],
        "ev_transform_fns": [_to_array],
    }

    print(f"  Loading base model: {model_id}", flush=True)
    module, patch_size = init_lightning(cfg)
    assert patch_size == PATCH_SIZE, (
        f"Toto patch_size mismatch (got {patch_size}, expected {PATCH_SIZE}); "
        "context_len divisibility may be wrong"
    )

    datamodule = get_datamodule(cfg, patch_size, custom_dataset, setup=True)

    _, best_ckpt_path, best_score = train(module, datamodule, cfg)
    print(f"  Training done. best_ckpt={best_ckpt_path}  best_val_loss={best_score}", flush=True)

    if not best_ckpt_path:
        raise RuntimeError(
            "Lightning ModelCheckpoint returned no best_model_path — "
            "fine-tuning did not produce a usable checkpoint."
        )

    stable_dir = ckpt_dir / "finetuned-ckpt"
    stable_dir.mkdir(parents=True, exist_ok=True)
    stable_ckpt = stable_dir / "best.ckpt"
    shutil.copy2(best_ckpt_path, stable_ckpt)
    (stable_dir / "BEST_CKPT.txt").write_text(str(best_ckpt_path))
    print(f"  Stable ckpt copy: {stable_ckpt}", flush=True)

    return str(stable_ckpt)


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


def _load_toto_for_inference(
    *,
    skip_finetune: bool,
    stable_ckpt: Path,
    model_id: str,
    device: str,
):
    """Return a Toto backbone ready for TotoForecaster, plus autocast dtype."""
    import torch
    from toto.model.toto import Toto

    if skip_finetune and not stable_ckpt.exists():
        raise FileNotFoundError(
            f"--skip-finetune passed but no checkpoint at {stable_ckpt}. "
            "Train first (drop --skip-finetune) or check --checkpoint-dir."
        )

    if stable_ckpt.exists():
        from toto.scripts.finetune_toto import load_finetuned_toto
        print(f"  Loading fine-tuned Toto from {stable_ckpt}...", flush=True)
        ft_module = load_finetuned_toto(model_id, str(stable_ckpt), map_location=device)
        toto_root = getattr(ft_module, "model", ft_module)
    else:
        # Should not happen with current main() flow (we always train first if no ckpt),
        # but kept as a safety net.
        print(f"  No checkpoint found; loading pretrained Toto from {model_id}...", flush=True)
        toto_root = Toto.from_pretrained(model_id).to(device).model

    autocast_dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else None
    )
    return toto_root, autocast_dtype


def run_finetuned_inference(
    *,
    stable_ckpt: Path,
    skip_finetune: bool,
    processed_dir: Path,
    symbol: str,
    output_dir: Path,
    context_len: int,
    stride: int,
    batch_size: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    num_samples: int,
    skip_existing: bool,
    base_model_id: str,
    checkpoint_dir: Path | None,
    num_steps: int,
    lr: float,
    device: str,
) -> None:
    out_check = output_dir / "toto_full_ft" / "mid" / symbol / "predictions.parquet"
    if skip_existing and out_check.exists():
        print(f"  SKIP {symbol}: predictions already exist at {out_check}", flush=True)
        return

    import torch
    from toto.inference.forecaster import TotoForecaster
    from toto.data.util.dataset import MaskedTimeseries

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
        print(
            f"    h={h:>4d}: γ_z={signal_thresholds[h]:.6f}  γ_raw={raw_gamma_thresholds[h]:.6e}",
            flush=True,
        )

    toto_root, autocast_dtype = _load_toto_for_inference(
        skip_finetune=skip_finetune,
        stable_ckpt=stable_ckpt,
        model_id=base_model_id,
        device=device,
    )
    forecaster = TotoForecaster(toto_root)
    if device.startswith("cuda"):
        try:
            toto_root.compile()
            print("  toto.compile() applied for inference.", flush=True)
        except Exception as e:
            print(f"  toto.compile() skipped: {e}", flush=True)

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
        B = len(batch_global)

        # Chunk into micro-batches for the forecaster (num_samples=20 is heavy).
        micro_outputs: list[np.ndarray] = []
        for mb_start in range(0, B, micro_batch_size):
            mb_end = min(mb_start + micro_batch_size, B)
            sub = batch_ctxs[mb_start:mb_end]
            stack = np.stack(sub, axis=0).astype(np.float32)             # [b, L]
            series = torch.from_numpy(stack).unsqueeze(1).to(device)     # [b, 1, L]
            padding_mask = torch.ones_like(series, dtype=torch.bool)
            id_mask = torch.zeros(series.shape, dtype=torch.long, device=device)
            ts_sec = torch.zeros(series.shape, dtype=torch.long, device=device)
            interval = torch.full(
                (series.shape[0], series.shape[1]), 1,
                dtype=torch.long, device=device,
            )
            inputs = MaskedTimeseries(
                series=series,
                padding_mask=padding_mask,
                id_mask=id_mask,
                timestamp_seconds=ts_sec,
                time_interval_seconds=interval,
            )
            ctx_mgr = (
                torch.autocast(device_type="cuda", dtype=autocast_dtype)
                if autocast_dtype is not None
                else nullcontext()
            )
            with torch.no_grad(), ctx_mgr:
                fc = forecaster.forecast(
                    inputs,
                    prediction_length=PRED_LEN,
                    num_samples=num_samples,
                    samples_per_batch=num_samples,
                )
            med = fc.median.float().cpu().numpy()
            if med.ndim == 3:
                med = med.squeeze(1)
            micro_outputs.append(med.astype(np.float32)[:, :PRED_LEN])
        pred_seqs = np.concatenate(micro_outputs, axis=0)                # [B, PRED_LEN]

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
        print(
            f"  [{b_idx+1}/{n_batches}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s",
            end="\r", flush=True,
        )

    print(flush=True)

    out_dir = output_dir / "toto_full_ft" / "mid" / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "predictions.parquet"

    sort_order = np.argsort(ts_out[:row], kind="stable")
    table = pa.table({
        "ts_event":          pa.array(ts_out[:row][sort_order]),
        "horizon":           pa.array(horizon_out[:row][sort_order]),
        "true_label":        pa.array(true_out[:row][sort_order]),
        "pred_class":        pa.array(pred_out[:row][sort_order]),
        "pred_return":       pa.array(ret_out[:row][sort_order]),
        "pred_mid_smooth":   pa.array(pred_smooth_out[:row][sort_order]),
        "actual_mid_smooth": pa.array(actual_smooth_out[:row][sort_order]),
        "date":              pa.array(date_out[:row][sort_order]),
    })
    provenance = build_run_metadata_toto_full_ft(
        base_model_id=base_model_id,
        symbol=symbol,
        context_len=context_len,
        stride=stride,
        horizons=list(HORIZONS),
        thresholds=signal_thresholds,
        threshold_source="calibrate_mid_z_thresholds",
        num_samples=num_samples,
        batch_size=batch_size,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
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
    parser.add_argument(
        "--symbols", nargs="+",
        default=["NVDA", "AMZN", "ARM", "DDOG", "TEAM", "SNPS"],
        help="Symbols to fine-tune on (default: all six).",
    )
    parser.add_argument("--model-id", type=str, default="Datadog/Toto-Open-Base-1.0",
                        help="HuggingFace model ID for base Toto.")
    parser.add_argument("--context-len", type=int, default=512, dest="context_len")
    parser.add_argument("--num-steps", type=int, default=1000, dest="num_steps")
    parser.add_argument("--batch-size", type=int, default=16, dest="batch_size",
                        help="Effective batch (= micro_batch * grad_accum). Validated at startup.")
    parser.add_argument("--micro-batch-size", type=int, default=4, dest="micro_batch_size",
                        help="Per-step micro-batch size (Toto-specific; bounds activation memory).")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        dest="grad_accum_steps",
                        help="Gradient accumulation steps. Effective batch = micro * accum.")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=20, dest="num_samples")
    parser.add_argument("--num-workers", type=int, default=0, dest="num_workers",
                        help="DataLoader num_workers passed to Toto FinetuneDataModule.")
    parser.add_argument("--val-check-interval", type=int, default=200, dest="val_check_interval",
                        help="Run validation every N optimization steps.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-finetune", action="store_true", dest="skip_finetune",
                        help="Skip fine-tuning; require an existing best.ckpt under checkpoint-dir.")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip inference if predictions.parquet already exists for a symbol.")
    args = parser.parse_args()

    effective = args.micro_batch_size * args.grad_accum_steps
    if effective != args.batch_size:
        print(
            f"NOTE: --batch-size={args.batch_size} != micro * accum ({effective}); "
            f"using effective batch {effective}.",
            flush=True,
        )
        args.batch_size = effective

    for symbol in args.symbols:
        print(f"\n{'='*60}")
        print(f"Symbol: {symbol}")
        print(f"{'='*60}")

        ckpt_root = args.checkpoint_dir / f"toto_full_{symbol}"
        stable_ckpt = ckpt_root / "finetuned-ckpt" / "best.ckpt"
        checkpoint_exists = stable_ckpt.exists()

        if not args.skip_finetune and not checkpoint_exists:
            print("\nPreparing training data...", flush=True)
            train_series = prepare_training_data(args.processed_dir, symbol, "train")
            train_lens = [len(s) for s in train_series]
            print(
                f"  Train: {len(train_series)} days, "
                f"{sum(train_lens):,} total events "
                f"(min={min(train_lens) if train_lens else 0:,}, "
                f"max={max(train_lens) if train_lens else 0:,})",
                flush=True,
            )

            val_series = prepare_training_data(args.processed_dir, symbol, "val")
            val_lens = [len(s) for s in val_series]
            print(
                f"  Val (external, not used by Lightning): {len(val_series)} days, "
                f"{sum(val_lens):,} total events. "
                f"Lightning's val_loss is computed on the tail of each training day "
                f"by FinetuneDataModule's internal split.",
                flush=True,
            )

            finetune_toto_full(
                train_series=train_series,
                output_path=ckpt_root,
                symbol=symbol,
                context_len=args.context_len,
                num_steps=args.num_steps,
                micro_batch_size=args.micro_batch_size,
                grad_accum_steps=args.grad_accum_steps,
                lr=args.lr,
                val_check_interval=args.val_check_interval,
                num_workers=args.num_workers,
                model_id=args.model_id,
            )
        else:
            reason = "--skip-finetune" if args.skip_finetune else "existing checkpoint on disk"
            print(f"\nUsing checkpoint at {stable_ckpt} ({reason}).", flush=True)

        print("\nRunning inference on test set...", flush=True)
        run_finetuned_inference(
            stable_ckpt=stable_ckpt,
            skip_finetune=args.skip_finetune,
            processed_dir=args.processed_dir,
            symbol=symbol,
            output_dir=args.output_dir,
            context_len=args.context_len,
            stride=args.stride,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            num_samples=args.num_samples,
            skip_existing=args.skip_existing,
            base_model_id=args.model_id,
            checkpoint_dir=stable_ckpt.parent,
            num_steps=args.num_steps,
            lr=args.lr,
            device=args.device,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
