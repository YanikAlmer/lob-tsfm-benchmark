#!/usr/bin/env python3
"""
finetune_timesfm_full.py — Vanilla full fine-tuning for TimesFM-2.5 on LOB spread data.

Trains **all parameters** of the native ``TimesFM_2p5_200M_torch_module``
(`google/timesfm-2.5-200m-pytorch`) — no PEFT, no parameter freezing. Validation
loss triggers the best-checkpoint save (early-stopping analogue).

This is the upper-bound counterpart to the LoRA fine-tuning in
``scripts/tsfm/finetune_timesfm.py``: both train against the same single-output-
patch (128-step) objective on the same native checkpoint, and both run
inference through ``wrapper.forecast(horizon=PRED_LEN, ...)`` — the native
auto-regressive decoder used by ``run_tsfm.py`` for zero-shot. The only thing
that differs between the two scripts is the trainable parameter set: LoRA
adapters on all linear projections vs. every parameter in the model.

Single-output-patch supervision is fundamental to TimesFM 2.5's architecture
(``config.output_patch_len = 128``). Long inference horizons (h > 128, including
the thesis's h = 1000) are produced by the wrapper's AR decoder at evaluation
time, identical to zero-shot. See ``docs/timesfm_finetune_decisions.md`` for
the methodological rationale.

Requires: pip install 'timesfm[torch]@git+https://github.com/google-research/timesfm.git' 'huggingface_hub>=0.30,<1.0' 'safetensors>=0.5.3' accelerate

Usage (from project root):
  python scripts/tsfm/finetune_timesfm_full.py \\
    --processed-dir "/path/to/processed" \\
    --output-dir    "results/tsfm/finetuned" \\
    --symbols       NVDA \\
    --context-len   512 \\
    --num-steps     1500 \\
    --batch-size    8 \\
    --gradient-accumulation-steps  2 \\
    --lr            1e-5 \\
    --device        cuda

Scope: TimesFM-2.5 full FT, per-symbol on rolling z-scored spread (`spread`).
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

OUTPUT_PATCH_LEN: int = 128
DEFAULT_MODEL_ID: str = "google/timesfm-2.5-200m-pytorch"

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
        "accelerate",
        "torch",
    )
    return {n: _pkg_version(n) for n in names}


def build_run_metadata_timesfm_full_ft(
    *,
    base_model_id: str,
    symbol: str,
    context_len: int,
    stride: int,
    horizons: list[int],
    thresholds: dict[int, float],
    threshold_source: str,
    num_train_samples: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    device: str,
    processed_dir: Path,
    num_steps: int,
    lr: float,
    checkpoint_dir: Path | None,
    train_horizon_len: int,
    inference_horizon_len: int,
) -> dict[str, Any]:
    gamma_thresholds = {str(h): float(thresholds[h]) for h in sorted(thresholds.keys())}
    eff_bs = batch_size * max(gradient_accumulation_steps, 1)
    return {
        "schema_version": "2",
        "model_name": "timesfm_full_ft",
        "model_id": base_model_id,
        "model_revision": _hf_revision(base_model_id),
        "model_variant": "timesfm2p5_full_ft_native",
        "signal": "spread",
        "symbol": symbol,
        "context_len": int(context_len),
        "pred_len": int(PRED_LEN),
        "smooth_k": int(SMOOTH_K),
        "stride": int(stride),
        "horizons": list(horizons),
        "train_horizon_len": int(train_horizon_len),
        "inference_horizon_len": int(inference_horizon_len),
        "num_train_samples": int(num_train_samples),
        "num_samples": 1,
        "torch_dtype": "bfloat16",
        "batch_size": int(batch_size),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "effective_batch_size": int(eff_bs),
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
    df = pd.read_parquet(parquet_path, columns=["ts_event", "spread", "split", "date"])
    df = df[df["split"] == split]

    series: list[np.ndarray] = []
    min_required = OUTPUT_PATCH_LEN + 100
    for _, day_df in df.groupby("date", sort=True):
        day_df = day_df.sort_values("ts_event")
        if len(day_df) < min_required:
            continue
        series.append(day_df["spread"].to_numpy(dtype=np.float32))
    return series


def _ensure_context_len(context_len: int) -> int:
    if context_len % 32 != 0:
        adjusted = (context_len // 32) * 32
        print(f"  WARN: context_len {context_len} not a multiple of 32; "
              f"using {adjusted} instead.", flush=True)
        return adjusted
    return context_len


class _RandomWindowDataset:
    def __init__(
        self,
        series_list: list[np.ndarray],
        context_len: int,
        horizon_len: int,
        num_samples: int,
        seed: int,
    ):
        import torch

        self._torch = torch
        self.series_list = series_list
        self.context_len = context_len
        self.horizon_len = horizon_len

        rng = np.random.default_rng(seed)
        min_len = context_len + horizon_len
        valid = [i for i, s in enumerate(series_list) if len(s) >= min_len]
        if not valid:
            raise ValueError(
                f"No series long enough for context_len={context_len} + "
                f"horizon_len={horizon_len}. Shortest: "
                f"{min(len(s) for s in series_list) if series_list else 0}"
            )

        self.samples: list[tuple[int, int]] = []
        for _ in range(num_samples):
            idx = int(rng.choice(valid))
            max_start = len(series_list[idx]) - min_len
            start = int(rng.integers(0, max_start + 1))
            self.samples.append((idx, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        idx, start = self.samples[i]
        s = self.series_list[idx]
        end = start + self.context_len + self.horizon_len
        ctx = self._torch.tensor(s[start: start + self.context_len], dtype=self._torch.float32)
        tgt = self._torch.tensor(s[start + self.context_len: end], dtype=self._torch.float32)
        return ctx, tgt


class _LastWindowDataset:
    def __init__(
        self,
        series_list: list[np.ndarray],
        context_len: int,
        horizon_len: int,
    ):
        import torch

        self._torch = torch
        self.items: list[tuple[Any, Any]] = []
        min_len = context_len + horizon_len
        for s in series_list:
            if len(s) >= min_len:
                ctx = torch.tensor(s[-min_len:-horizon_len], dtype=torch.float32)
                tgt = torch.tensor(s[-horizon_len:], dtype=torch.float32)
                self.items.append((ctx, tgt))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


def _count_trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _optimizer_steps_per_epoch(n_micro_batches: int, accumulation_steps: int) -> int:
    if accumulation_steps <= 1:
        return n_micro_batches
    return (n_micro_batches + accumulation_steps - 1) // accumulation_steps


def _prefill_single_patch_loss(
    model,
    context_t,
    target_t,
    p_in: int,
    o_out: int,
    q_total: int,
    aridx: int,
):
    """Single-output-patch MSE in normalized space (mirrors decode() prefill).

    See ``scripts/tsfm/finetune_timesfm.py:_prefill_single_patch_loss`` for the
    full annotated version; the two scripts share this objective by design so
    LoRA and full FT can be compared apples-to-apples.
    """
    import torch
    import torch.nn.functional as F
    from timesfm.torch.util import revin, update_running_stats

    B = context_t.shape[0]
    patched_inputs = context_t.view(B, -1, p_in)
    num_patches = patched_inputs.shape[1]
    patched_masks = torch.zeros_like(patched_inputs, dtype=torch.bool)

    n = torch.zeros(B, device=context_t.device, dtype=context_t.dtype)
    mu = torch.zeros(B, device=context_t.device, dtype=context_t.dtype)
    sigma = torch.zeros(B, device=context_t.device, dtype=context_t.dtype)
    patch_mus: list = []
    patch_sigmas: list = []
    for i in range(num_patches):
        (n, mu, sigma), _ = update_running_stats(
            n, mu, sigma, patched_inputs[:, i], patched_masks[:, i]
        )
        patch_mus.append(mu)
        patch_sigmas.append(sigma)
    context_mu = torch.stack(patch_mus, dim=1)
    context_sigma = torch.stack(patch_sigmas, dim=1)
    last_mu, last_sigma = mu, sigma

    normed_inputs = revin(patched_inputs, context_mu, context_sigma, reverse=False)
    normed_inputs = torch.where(patched_masks, torch.zeros_like(normed_inputs), normed_inputs)

    (_, _, normed_outputs, _), _ = model(normed_inputs, patched_masks)
    last_patch_normed = normed_outputs[:, -1, :].view(B, o_out, q_total)
    last_patch_point = last_patch_normed[..., aridx]

    target_normed = revin(target_t, last_mu, last_sigma, reverse=False)
    return F.mse_loss(last_patch_point, target_normed)


def finetune_timesfm_full(
    train_series: list[np.ndarray],
    val_series: list[np.ndarray] | None,
    output_path: Path,
    context_len: int = 512,
    num_steps: int = 1500,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    lr: float = 1e-5,
    num_train_samples: int = 5000,
    device: str = "cuda",
    model_id: str = DEFAULT_MODEL_ID,
) -> Path:
    """Full fine-tune native TimesFM-2.5; save best-val checkpoint to ``output_path``."""
    import torch
    import timesfm
    from torch.utils.data import DataLoader
    from safetensors.torch import save_file

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    acc = max(1, int(gradient_accumulation_steps))

    print(f"  Loading base model (native): {model_id}", flush=True)
    wrapper = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id, torch_compile=False)
    base_module = wrapper.model

    base_module = base_module.to(device)
    base_module.train()
    use_amp = device != "cpu"

    p_in = base_module.p
    o_out = base_module.o
    q_total = base_module.q
    aridx = base_module.aridx
    assert o_out == OUTPUT_PATCH_LEN, (
        f"Expected output_patch_len={OUTPUT_PATCH_LEN}, got {o_out} — "
        "TimesFM-2.5 architecture changed?"
    )

    eff_context_len = (context_len // p_in) * p_in
    if eff_context_len != context_len:
        print(f"  WARN: aligned context_len {context_len} → {eff_context_len} "
              f"(multiple of patch={p_in}).", flush=True)
    horizon_len_train = o_out

    for param in base_module.parameters():
        param.requires_grad_(True)
    n_trainable = _count_trainable_params(base_module)
    print(f"  Full FT: {n_trainable:,} trainable parameters", flush=True)

    print(f"  Pre-sampling {num_train_samples} training windows "
          f"(context={eff_context_len}, train_horizon={horizon_len_train})",
          flush=True)
    train_ds = _RandomWindowDataset(
        train_series, eff_context_len, horizon_len_train, num_train_samples, SEED,
    )
    val_ds = _LastWindowDataset(val_series, eff_context_len, horizon_len_train) if val_series else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds and len(val_ds) > 0 else None

    n_micro_per_epoch = max(len(train_loader), 1)
    epochs = max(1, (num_steps + n_micro_per_epoch - 1) // n_micro_per_epoch)
    opt_steps_per_epoch = _optimizer_steps_per_epoch(n_micro_per_epoch, acc)
    total_optimizer_steps = epochs * opt_steps_per_epoch
    print(f"  Training: {epochs} epochs × ~{n_micro_per_epoch} micro-batches/epoch "
          f"(acc={acc}) → {total_optimizer_steps} optimizer steps "
          f"(target micro-steps was {num_steps}).", flush=True)

    optimizer = torch.optim.AdamW(base_module.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_optimizer_steps)

    best_val_loss = float("inf")
    micro_step = 0
    opt_step = 0
    t0 = time.time()

    forward_dtype = torch.float32

    for epoch in range(1, epochs + 1):
        base_module.train()
        epoch_loss = 0.0
        n_batches = 0
        accum_count = 0
        optimizer.zero_grad(set_to_none=True)

        for context, target_vals in train_loader:
            context = context.to(device, dtype=forward_dtype)
            target_vals = target_vals.to(device, dtype=forward_dtype)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = _prefill_single_patch_loss(
                    base_module, context, target_vals,
                    p_in=p_in, o_out=o_out, q_total=q_total, aridx=aridx,
                )
            loss_scaled = loss / acc
            loss_scaled.backward()
            accum_count += 1
            micro_step += 1
            n_batches += 1
            epoch_loss += float(loss.item())

            if accum_count >= acc:
                torch.nn.utils.clip_grad_norm_(base_module.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1
                accum_count = 0

        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(base_module.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            opt_step += 1

        avg_train = epoch_loss / max(n_batches, 1)

        avg_val: float | None = None
        if val_loader is not None:
            base_module.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for context, target_vals in val_loader:
                    context = context.to(device, dtype=forward_dtype)
                    target_vals = target_vals.to(device, dtype=forward_dtype)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        v = _prefill_single_patch_loss(
                            base_module, context, target_vals,
                            p_in=p_in, o_out=o_out, q_total=q_total, aridx=aridx,
                        )
                    val_loss += float(v.item())
                    val_batches += 1
            avg_val = val_loss / max(val_batches, 1)

        elapsed = time.time() - t0
        if avg_val is None:
            print(f"  Epoch {epoch}/{epochs}  micro_step={micro_step}  opt_step={opt_step}  "
                  f"train_loss={avg_train:.4f}  elapsed={elapsed:.0f}s", flush=True)
        else:
            print(f"  Epoch {epoch}/{epochs}  micro_step={micro_step}  opt_step={opt_step}  "
                  f"train_loss={avg_train:.4f}  val_loss={avg_val:.4f}  "
                  f"elapsed={elapsed:.0f}s", flush=True)
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                # Save the native state_dict in the layout `from_pretrained` expects.
                save_file(base_module.state_dict(), str(output_path / "model.safetensors"))
                print(f"    ✓ saved best checkpoint → {output_path}", flush=True)

    if val_loader is None or best_val_loss == float("inf"):
        save_file(base_module.state_dict(), str(output_path / "model.safetensors"))
        print(f"  Final checkpoint saved → {output_path}", flush=True)

    return output_path


def calibrate_signal_thresholds(
    signal: np.ndarray,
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
        day_signal = signal[day_idx]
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


def _load_full_ft_wrapper(
    checkpoint_dir: Path,
    device: str,
    max_horizon: int,
    max_context: int,
    per_core_batch_size: int,
):
    """Load a full-FT TimesFM-2.5 checkpoint and compile the forecast graph.

    The checkpoint directory must contain ``model.safetensors`` (saved by this
    script's training loop). We load it via the standard
    ``TimesFM_2p5_200M_torch.from_pretrained(<local_dir>, ...)`` entry point so
    the resulting wrapper is byte-for-byte equivalent to a freshly downloaded
    one — making the inference path identical to zero-shot.
    """
    import torch
    import timesfm

    wrapper = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        str(checkpoint_dir), torch_compile=False,
    )
    wrapper.model = wrapper.model.to(device)
    wrapper.model.eval()
    wrapper._autocast_dtype = torch.bfloat16 if device != "cpu" else None
    wrapper.compile(
        timesfm.ForecastConfig(
            max_context=int(max_context),
            max_horizon=int(max_horizon),
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
            per_core_batch_size=int(per_core_batch_size),
        )
    )
    return wrapper


def run_finetuned_inference(
    wrapper,
    processed_dir: Path,
    symbol: str,
    output_dir: Path,
    context_len: int,
    stride: int,
    batch_size: int,
    num_train_samples: int,
    gradient_accumulation_steps: int,
    skip_existing: bool = False,
    base_model_id: str = DEFAULT_MODEL_ID,
    checkpoint_dir: Path | None = None,
    num_steps: int = 1500,
    lr: float = 1e-5,
    device: str = "cpu",
) -> None:
    import torch

    out_check = output_dir / "timesfm_full_ft" / "spread" / symbol / "predictions.parquet"
    if skip_existing and out_check.exists():
        print(f"  SKIP {symbol}: predictions already exist at {out_check}", flush=True)
        return

    parquet_path = processed_dir / symbol / "features_labels.parquet"
    stats_path = processed_dir / symbol / "stats.json"

    needed_cols = ["ts_event", "mid_raw", "spread", "split", "date"] + [
        f"label_{h}" for h in HORIZONS
    ]
    df = pd.read_parquet(parquet_path, columns=needed_cols)
    with open(stats_path) as f:
        stats = json.load(f)
    raw_gamma_thresholds = {int(k): float(v) for k, v in stats["gamma_thresholds"].items()}

    mid_raw = df["mid_raw"].values.astype(np.float64)
    spread = df["spread"].values.astype(np.float32)
    split_arr = df["split"].values
    date_arr = df["date"].values
    ts_event = df["ts_event"].values
    labels_arr = df[[f"label_{h}" for h in HORIZONS]].values.astype(np.int8)
    label_1000 = labels_arr[:, HORIZONS.index(1000)]

    print("  Calibrating spread thresholds on training split...", flush=True)
    signal_thresholds = calibrate_signal_thresholds(spread, split_arr, date_arr)
    for h in HORIZONS:
        print(f"    h={h:>4d}: γ_spread={signal_thresholds[h]:.6f}  "
              f"γ_raw={raw_gamma_thresholds[h]:.6e}", flush=True)

    global_indices: list[int] = []
    contexts: list[np.ndarray] = []
    sig_vals: list[float] = []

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
            contexts.append(spread[global_t - context_len: global_t])
            sig_vals.append(float(spread[global_t]))

    n_windows = len(global_indices)
    print(f"  {n_windows} test windows to predict", flush=True)
    if n_windows == 0:
        return

    global_indices_arr = np.array(global_indices, dtype=np.int64)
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
        batch_global = global_indices_arr[bs:be]
        batch_ctxs = [np.asarray(c, dtype=np.float32) for c in contexts[bs:be]]
        batch_sig_t = sig_at_t[bs:be]

        _ac = getattr(wrapper, "_autocast_dtype", None)
        if _ac is not None:
            with torch.autocast(device_type="cuda", dtype=_ac):
                point_forecast, _quantile_forecast = wrapper.forecast(
                    horizon=PRED_LEN, inputs=batch_ctxs,
                )
        else:
            point_forecast, _quantile_forecast = wrapper.forecast(
                horizon=PRED_LEN, inputs=batch_ctxs,
            )
        pred_seqs = np.asarray(point_forecast, dtype=np.float32)[:, :PRED_LEN]
        if pred_seqs.shape[1] < PRED_LEN:
            raise RuntimeError(
                f"wrapper.forecast returned only {pred_seqs.shape[1]} steps "
                f"(need {PRED_LEN}). Check ForecastConfig.max_horizon."
            )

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

    out_dir = output_dir / "timesfm_full_ft" / "spread" / symbol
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
    provenance = build_run_metadata_timesfm_full_ft(
        base_model_id=base_model_id,
        symbol=symbol,
        context_len=context_len,
        stride=stride,
        horizons=list(HORIZONS),
        thresholds=signal_thresholds,
        threshold_source="calibrate_signal_thresholds(spread)",
        num_train_samples=num_train_samples,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        device=device,
        processed_dir=processed_dir,
        num_steps=num_steps,
        lr=lr,
        checkpoint_dir=checkpoint_dir,
        train_horizon_len=OUTPUT_PATCH_LEN,
        inference_horizon_len=PRED_LEN,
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
                        help="Symbols to fine-tune on.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID,
                        help="HuggingFace model ID for base TimesFM-2.5 "
                             "(native PyTorch checkpoint).")
    parser.add_argument("--context-len", type=int, default=512, dest="context_len",
                        help="Must be a multiple of 32 (TimesFM input patch size).")
    parser.add_argument("--num-steps", type=int, default=1500, dest="num_steps")
    parser.add_argument("--batch-size", type=int, default=8, dest="batch_size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2,
                        dest="gradient_accumulation_steps",
                        help="Micro-batches per optimizer step (VRAM vs effective batch size).")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num-train-samples", type=int, default=5000, dest="num_train_samples",
                        help="Random training windows to pre-sample per symbol.")
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-finetune", action="store_true", dest="skip_finetune",
                        help="Skip fine-tuning, only run inference (requires existing checkpoint).")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip inference if predictions.parquet already exists for a symbol.")
    args = parser.parse_args()

    args.context_len = _ensure_context_len(args.context_len)

    for symbol in args.symbols:
        print(f"\n{'='*60}")
        print(f"Symbol: {symbol}")
        print(f"{'='*60}")

        ckpt_dir = args.checkpoint_dir / f"timesfm_full_{symbol}"
        ckpt_load_dir = ckpt_dir / "finetuned-ckpt"

        # Detect a native full-FT checkpoint by looking for model.safetensors.
        checkpoint_exists = (ckpt_load_dir / "model.safetensors").exists()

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

            finetune_timesfm_full(
                train_series=train_series,
                val_series=val_series if val_series else None,
                output_path=ckpt_load_dir,
                context_len=args.context_len,
                num_steps=args.num_steps,
                batch_size=args.batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                lr=args.lr,
                num_train_samples=args.num_train_samples,
                device=args.device,
                model_id=args.model_id,
            )

        reason = "--skip-finetune" if args.skip_finetune else (
            "existing checkpoint on disk" if checkpoint_exists else "freshly trained checkpoint"
        )
        print(f"\nLoading fine-tuned model from {ckpt_load_dir} ({reason})...", flush=True)
        wrapper = _load_full_ft_wrapper(
            checkpoint_dir=ckpt_load_dir,
            device=args.device,
            max_horizon=PRED_LEN,
            max_context=args.context_len,
            per_core_batch_size=args.batch_size,
        )

        print("\nRunning inference on test set...", flush=True)
        run_finetuned_inference(
            wrapper=wrapper,
            processed_dir=args.processed_dir,
            symbol=symbol,
            output_dir=args.output_dir,
            context_len=args.context_len,
            stride=args.stride,
            batch_size=args.batch_size,
            num_train_samples=args.num_train_samples,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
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
