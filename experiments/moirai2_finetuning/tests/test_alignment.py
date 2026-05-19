"""Verification step 5 (plan): multi-token target alignment unit test.

This is the load-bearing correctness anchor. The Moirai-2 v2 paper does not
specify whether the k-th output slot at position ``t`` predicts patch
``t + k`` or ``t + k + 1``. Inspection of ``Moirai2Forecast.forward``
suggests ``t + k + 1`` (i.e. ``align_offset=1``), but we verify empirically:

  * Run a fresh ``Moirai2Module`` (no LoRA) on a smooth synthetic signal.
  * Compute the per-k quantile loss under both candidate alignments.
  * The correct alignment should produce a substantially smaller loss
    because the pretrained model is well-calibrated only when targets are
    aligned the way pretraining was set up.

If the difference is ambiguous (within ~10%), record both numbers and
decide based on which alignment makes the inference-time predictor agree
with the training-mode forward at zero-shot.

Run from project root:

    .venv311/bin/python -m experiments.moirai2_finetuning.tests.test_alignment

No GPU / no parquet needed — synthetic sinusoidal data.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from experiments.moirai2_finetuning.data import collate_windows, window_to_tensors
from experiments.moirai2_finetuning.lit_module import Moirai2Finetune, _shift_left
from experiments.moirai2_finetuning.lora_utils import LoraConfigArgs


MODEL_ID = "Salesforce/moirai-2.0-R-small"
CTX = 512
SEED = 42


def _synthetic_sinusoid(n: int, periods: float = 8.0, noise: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    t = np.linspace(0.0, periods * 2 * np.pi, n, dtype=np.float64)
    return (np.sin(t) + noise * rng.standard_normal(n)).astype(np.float32)


def _loss_under_offset(
    module: Moirai2Finetune,
    batch: dict[str, torch.Tensor],
    offset: int,
) -> float:
    """Recompute per-k loss for a chosen alignment offset, without persistent
    mutation of the module's state.
    """
    saved = module.align_offset
    module.align_offset = offset
    try:
        with torch.no_grad():
            loss = module._shared_step(batch)
    finally:
        module.align_offset = saved
    return float(loss.item())


def main() -> None:
    torch.manual_seed(SEED)

    print(f"→ Loading Moirai2Finetune ({MODEL_ID}) …", flush=True)
    module = Moirai2Finetune(
        model_id=MODEL_ID,
        lora=LoraConfigArgs(),
        num_training_steps=100,
        warmup_steps=10,
    )
    module.eval()

    P = module.patch_size
    K = module.num_predict_token
    window_len = CTX + P * K
    print(f"  patch_size={P}, K={K}, window_len={window_len}", flush=True)

    signal = _synthetic_sinusoid(window_len)
    batch = collate_windows([window_to_tensors(signal, P)])

    print("→ Computing per-k loss under candidate alignments …", flush=True)
    loss_t_plus_k     = _loss_under_offset(module, batch, offset=0)  # slot k → t + k
    loss_t_plus_k_p1  = _loss_under_offset(module, batch, offset=1)  # slot k → t + k + 1

    print(f"  align_offset=0 (slot k predicts t+k)   → loss = {loss_t_plus_k:.6f}",
          flush=True)
    print(f"  align_offset=1 (slot k predicts t+k+1) → loss = {loss_t_plus_k_p1:.6f}",
          flush=True)

    diff_pct = abs(loss_t_plus_k - loss_t_plus_k_p1) / max(min(loss_t_plus_k, loss_t_plus_k_p1), 1e-9) * 100
    chosen = "align_offset=1" if loss_t_plus_k_p1 < loss_t_plus_k else "align_offset=0"
    print(f"  Δ = {diff_pct:.2f}%  →  preferred: {chosen}", flush=True)

    # Sanity bounds — sinusoid loss should be small under correct alignment
    # (pretrained model handles smooth signals well). Treat <0.5 as healthy.
    best_loss = min(loss_t_plus_k, loss_t_plus_k_p1)
    if best_loss > 1.0:
        print("  WARNING: best loss > 1.0 — alignment may still be wrong, "
              "or scaler standardisation is suspect.", flush=True)

    if diff_pct < 5.0:
        print("  CAUTION: alignment is ambiguous (Δ < 5%). Run the predictor "
              "consistency test in the Colab notebook to disambiguate.",
              flush=True)
        sys.exit(0)  # don't fail — just flag

    print(f"\n→ Recommended config: align_offset = "
          f"{1 if loss_t_plus_k_p1 < loss_t_plus_k else 0}", flush=True)


if __name__ == "__main__":
    main()
