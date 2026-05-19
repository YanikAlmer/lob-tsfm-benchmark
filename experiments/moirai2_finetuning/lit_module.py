"""``Moirai2Finetune`` — Lightning module that wraps ``Moirai2Module`` with
LoRA adapters and trains it under a causal, multi-token quantile objective.

Inference is handled separately (see ``inference.py``) via the existing
``Moirai2Forecast`` predictor wrapped around the merged base module — this
module is concerned only with the training/validation step.

Multi-token target alignment
----------------------------

``Moirai2Module``'s ``out_proj`` emits, at every position ``t``, predictions
for the *next* K patches. Concretely, the output reshapes to
``(B, S, K, Q, P)`` where ``K = num_predict_token`` and the k-th slot
(0-indexed) corresponds to the prediction for position ``t + k + 1``. This
matches the inference behavior in ``Moirai2Forecast.forward``, which assigns
the model's ``K`` outputs at ``pred_index = context_token - 1`` to
``assign_index = context_token``.

If verification step 5 (alignment unit test) shows this offset is wrong, set
``align_offset=0`` to switch to "k-th slot predicts ``t + k``" — see the
``--align-offset`` CLI flag.
"""

from __future__ import annotations

from typing import Any

import lightning as L
import torch
import torch.nn as nn

from .lora_utils import LoraConfigArgs, attach_lora, audit_trainable


def _shift_left(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift along the seq-len axis (dim=1), padding the trailing slots with
    zeros. ``x.shape[1]`` must be the sequence axis. Returns a tensor of the
    same shape; positions ``[S - shift:]`` are zero-filled.
    """
    if shift <= 0:
        return x.clone()
    return torch.cat(
        [x[:, shift:], torch.zeros_like(x[:, :shift])],
        dim=1,
    )


class Moirai2Finetune(L.LightningModule):
    """LoRA fine-tuning Lightning module for Moirai-2.

    Loads the pretrained ``Moirai2Module``, freezes it, attaches PEFT LoRA
    adapters, and supervises the multi-token output head with a causal,
    next-K-patch quantile (pinball) loss.
    """

    def __init__(
        self,
        model_id: str,
        lora: LoraConfigArgs | dict,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        warmup_steps: int = 50,
        num_training_steps: int = 1000,
        align_offset: int = 1,
    ):
        super().__init__()
        # Accept either a LoraConfigArgs (fresh construction) or a dict
        # (Lightning checkpoint reload via load_from_checkpoint, which calls
        # __init__(**hparams) with hparams['lora'] stored as a dict).
        if isinstance(lora, dict):
            lora = LoraConfigArgs(
                r=int(lora["r"]),
                alpha=int(lora["alpha"]),
                dropout=float(lora["dropout"]),
                target_modules=tuple(lora["target_modules"]),
            )
        # Save as dict — Lightning's hparams JSON-serializes which can choke
        # on dataclasses with tuples.
        self.save_hyperparameters(
            {
                "model_id": model_id,
                "lora": {
                    "r": lora.r,
                    "alpha": lora.alpha,
                    "dropout": lora.dropout,
                    "target_modules": list(lora.target_modules),
                },
                "lr": lr,
                "weight_decay": weight_decay,
                "warmup_steps": warmup_steps,
                "num_training_steps": num_training_steps,
                "align_offset": align_offset,
            }
        )

        # Import inside __init__ so module discovery does not require uni2ts.
        # Use the submodule path explicitly — older uni2ts versions don't
        # re-export PackedQuantileMAELoss from the top-level packed/__init__.
        try:
            from uni2ts.loss.packed import PackedQuantileMAELoss
        except ImportError:
            from uni2ts.loss.packed.quantile import PackedQuantileMAELoss
        from uni2ts.model.moirai2 import Moirai2Module

        base = Moirai2Module.from_pretrained(model_id)
        self.peft_model: nn.Module = attach_lora(base, lora)
        self._base_ref: nn.Module = base  # convenience handle to the underlying module

        # Cache pretrained head structure for the loss + shape audits.
        self.num_predict_token: int = int(base.num_predict_token)
        self.num_quantiles: int = int(base.num_quantiles)
        self.patch_size: int = int(base.patch_size)
        self.quantile_levels: tuple[float, ...] = tuple(base.quantile_levels)

        self.loss_fn = PackedQuantileMAELoss(quantile_levels=self.quantile_levels)
        self.align_offset = int(align_offset)

    # ── Forward + loss ──────────────────────────────────────────────────────

    def _forward_module(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Call the (PEFT-wrapped) ``Moirai2Module`` in training mode.

        Returns ``(preds, scaled_target)`` of shapes
        ``(B, S, K*Q*P)`` and ``(B, S, P)`` respectively.
        """
        return self.peft_model(
            target=batch["target"],
            observed_mask=batch["observed_mask"],
            sample_id=batch["sample_id"],
            time_id=batch["time_id"],
            variate_id=batch["variate_id"],
            prediction_mask=batch["prediction_mask"],
            training_mode=True,
        )

    def _per_k_loss(
        self,
        preds: torch.Tensor,           # (B, S, K*Q*P)
        scaled_target: torch.Tensor,   # (B, S, P)
        observed_mask: torch.Tensor,   # (B, S, P)
        sample_id: torch.Tensor,       # (B, S)
        variate_id: torch.Tensor,      # (B, S)
    ) -> torch.Tensor:
        B, S, _ = preds.shape
        K, Q, P = self.num_predict_token, self.num_quantiles, self.patch_size

        # (B, S, K, Q, P) — slot k predicts position t + k + align_offset
        preds_kqp = preds.view(B, S, K, Q, P)

        per_k_losses: list[torch.Tensor] = []
        for k in range(K):
            offset = k + self.align_offset  # 1-indexed by default → t+1, t+2, ...
            if offset >= S:
                # No supervision possible for this k under the current window length.
                continue
            # pred_k flattened to (B, S, Q*P) for PackedQuantileMAELoss contract.
            pred_k_flat = preds_kqp[:, :, k, :, :].reshape(B, S, Q * P)
            target_k = _shift_left(scaled_target, offset)
            observed_mask_k = _shift_left(observed_mask, offset)

            # Predict only where the shifted slot still lies inside the window.
            pred_mask_k = torch.zeros(B, S, dtype=torch.bool, device=preds.device)
            pred_mask_k[:, : S - offset] = True

            loss_k = self.loss_fn(
                pred=pred_k_flat,
                target=target_k,
                prediction_mask=pred_mask_k,
                observed_mask=observed_mask_k,
                sample_id=sample_id,
                variate_id=variate_id,
            )
            per_k_losses.append(loss_k)

        if not per_k_losses:
            raise RuntimeError(
                f"No valid k offsets given window of length S={S}, K={K}, "
                f"align_offset={self.align_offset}. Increase context_len or K."
            )
        return torch.stack(per_k_losses).mean()

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        preds, scaled_target = self._forward_module(batch)
        return self._per_k_loss(
            preds=preds,
            scaled_target=scaled_target,
            observed_mask=batch["observed_mask"],
            sample_id=batch["sample_id"],
            variate_id=batch["variate_id"],
        )

    # ── Lightning hooks ─────────────────────────────────────────────────────

    def training_step(self, batch: dict[str, torch.Tensor], _idx: int) -> torch.Tensor:
        loss = self._shared_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], _idx: int) -> torch.Tensor:
        loss = self._shared_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self) -> dict[str, Any]:
        trainable = [p for p in self.peft_model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(
            trainable,
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        # Cosine with warmup — fall back to plain cosine if num_training_steps unknown.
        try:
            from torch.optim.lr_scheduler import (
                CosineAnnealingLR,
                LambdaLR,
                SequentialLR,
            )

            warmup_steps = max(1, int(self.hparams.warmup_steps))
            total_steps = max(warmup_steps + 1, int(self.hparams.num_training_steps))
            warmup = LambdaLR(optim, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps))
            cosine = CosineAnnealingLR(optim, T_max=total_steps - warmup_steps)
            scheduler = SequentialLR(
                optim, schedulers=[warmup, cosine], milestones=[warmup_steps]
            )
        except ImportError:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=int(self.hparams.num_training_steps)
            )
        return {
            "optimizer": optim,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # ── Convenience helpers ─────────────────────────────────────────────────

    def audit(self) -> dict[str, int]:
        """Run the trainable-param audit on the PEFT model. Useful inside
        ``tests/`` and at the start of training.
        """
        return audit_trainable(self.peft_model, verbose=True)

    def merged_base_module(self) -> nn.Module:
        """Return a plain ``Moirai2Module`` with LoRA adapters merged in.

        Use this when handing the model off to ``Moirai2Forecast`` for
        inference. The PEFT wrapper is dropped; downstream code that expects
        a ``Moirai2Module`` parent works unchanged.
        """
        from peft import PeftModel

        if isinstance(self.peft_model, PeftModel):
            return self.peft_model.merge_and_unload()
        return self.peft_model  # already a plain module (e.g. tests)
