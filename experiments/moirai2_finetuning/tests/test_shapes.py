"""Verification step 1 (plan): shape-sanity end-to-end.

Asserts:
  (1) ``data.window_to_tensors`` returns six tensors with the documented shapes
      and dtypes for a synthetic 1-D window.
  (2) ``Moirai2Module.from_pretrained(model_id)`` accepts those tensors via
      the PEFT-wrapped forward and returns
      ``preds: (B, S, K*Q*P)`` and ``scaled_target: (B, S, P)``.
  (3) The Lightning module's per-k quantile loss runs to a finite scalar.

Run from project root:

    .venv311/bin/python -m experiments.moirai2_finetuning.tests.test_shapes

No GPU / no parquet needed — uses random synthetic data.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from experiments.moirai2_finetuning.data import collate_windows, window_to_tensors
from experiments.moirai2_finetuning.lit_module import Moirai2Finetune
from experiments.moirai2_finetuning.lora_utils import LoraConfigArgs


MODEL_ID = "Salesforce/moirai-2.0-R-small"
CTX = 512
PATCH = 16  # informational; checked against pretrained module's patch_size
B = 2
SEED = 42


def _check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not ok:
        sys.exit(1)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("→ Loading Moirai2Finetune (cold-cache downloads weights once) …", flush=True)
    module = Moirai2Finetune(
        model_id=MODEL_ID,
        lora=LoraConfigArgs(),
        num_training_steps=100,
        warmup_steps=10,
    )
    module.eval()

    K = module.num_predict_token
    Q = module.num_quantiles
    P = module.patch_size
    print(f"  pretrained head: K={K}, Q={Q}, P={P}, quantile_levels={module.quantile_levels}",
          flush=True)
    _check("patch_size from pretrained matches expected 16", P == PATCH, f"P={P}")

    # ── Test (1): window_to_tensors shapes ────────────────────────────────
    window_len = CTX + P * K
    num_tokens = window_len // P
    rng = np.random.default_rng(SEED)
    windows = [rng.standard_normal(window_len).astype(np.float32) for _ in range(B)]
    batch_items = [window_to_tensors(w, P) for w in windows]
    batch = collate_windows(batch_items)
    _check("target shape (B, S, P)", batch["target"].shape == (B, num_tokens, P))
    _check("observed_mask shape (B, S, P)",
           batch["observed_mask"].shape == (B, num_tokens, P))
    _check("sample_id shape (B, S) long",
           batch["sample_id"].shape == (B, num_tokens) and batch["sample_id"].dtype == torch.long)
    _check("time_id shape (B, S) long",
           batch["time_id"].shape == (B, num_tokens) and batch["time_id"].dtype == torch.long)
    _check("variate_id shape (B, S) long",
           batch["variate_id"].shape == (B, num_tokens) and batch["variate_id"].dtype == torch.long)
    _check("prediction_mask all False",
           bool((~batch["prediction_mask"]).all()))

    # ── Test (2): forward through PEFT-wrapped module ──────────────────────
    print(f"→ Forward pass (B={B}, S={num_tokens}) …", flush=True)
    with torch.no_grad():
        preds, scaled_target = module._forward_module(batch)
    expected_preds = (B, num_tokens, K * Q * P)
    expected_target = (B, num_tokens, P)
    _check(f"preds shape == {expected_preds}", preds.shape == torch.Size(expected_preds),
           f"got {tuple(preds.shape)}")
    _check(f"scaled_target shape == {expected_target}",
           scaled_target.shape == torch.Size(expected_target),
           f"got {tuple(scaled_target.shape)}")
    _check("preds finite", torch.isfinite(preds).all().item())
    _check("scaled_target finite", torch.isfinite(scaled_target).all().item())

    # ── Test (3): per-k loss returns a finite scalar ──────────────────────
    print("→ Running per-k loss …", flush=True)
    loss = module._shared_step(batch)
    _check("loss is scalar tensor", loss.shape == torch.Size([]))
    _check("loss is finite", torch.isfinite(loss).item(), f"loss={loss.item():.4f}")
    _check("loss > 0 (initial)", loss.item() > 0, f"loss={loss.item():.4f}")

    # ── Test (4): trainable-param audit (verification step 3 in plan) ─────
    print("→ Auditing trainable parameters …", flush=True)
    summary = module.audit()
    _check("at least one LoRA param trainable", summary["trainable_params"] > 0)
    _check("LoRA params are a small fraction (<5%)",
           summary["trainable_fraction_bp"] < 500,
           f"{summary['trainable_fraction_bp']/100:.2f}%")

    print("\nAll shape/sanity checks passed.", flush=True)


if __name__ == "__main__":
    main()
