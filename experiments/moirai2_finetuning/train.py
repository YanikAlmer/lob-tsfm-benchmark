"""Per-symbol orchestrator: train Moirai-2 with LoRA, then run inference.

Usage (from project root):

    python -m experiments.moirai2_finetuning.train \\
      --processed-dir   data/processed \\
      --output-dir      results/tsfm/finetuned \\
      --checkpoint-dir  results/tsfm/ft_checkpoints \\
      --symbols         NVDA AMZN ARM DDOG SNPS TEAM \\
      --context-len     512 \\
      --num-steps       1000 \\
      --batch-size      16 \\
      --lr              1e-4 \\
      --lora-r          8 \\
      --lora-alpha      16

For each symbol:
  1. Load training + validation mid_z series.
  2. Train ``Moirai2Finetune`` with LoRA via Lightning.
  3. Save the PEFT adapter to ``ft_checkpoints/moirai2_{SYMBOL}/``.
  4. Reload, ``merge_and_unload``, hand off to ``inference.run_inference_for_symbol``.
  5. Predictions go to ``finetuned/moirai2_lora/mid/{SYMBOL}/predictions.parquet``.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (
    Moirai2ValDataset,
    Moirai2WindowDataset,
    collate_windows,
    load_signal_series,
)
from .inference import HORIZONS, PRED_LEN, SEED, run_inference_for_symbol
from .lit_module import Moirai2Finetune
from .lora_utils import LoraConfigArgs


DEFAULT_MODEL_ID = "Salesforce/moirai-2.0-R-small"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(
    processed_dir: Path,
    symbol: str,
    *,
    context_len: int,
    patch_size: int,
    num_predict_token: int,
    num_train_samples: int,
    num_val_samples: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    train_series = load_signal_series(processed_dir, symbol, split="train")
    val_series = load_signal_series(processed_dir, symbol, split="val")
    print(f"  train days: {len(train_series)}  /  val days: {len(val_series)}", flush=True)

    train_ds = Moirai2WindowDataset(
        series=train_series,
        context_len=context_len,
        patch_size=patch_size,
        num_predict_token=num_predict_token,
        num_samples=num_train_samples,
        seed=seed,
    )
    val_ds = Moirai2ValDataset(
        series=val_series,
        context_len=context_len,
        patch_size=patch_size,
        num_predict_token=num_predict_token,
        max_samples=num_val_samples,
    )

    common = dict(
        collate_fn=collate_windows,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    return train_dl, val_dl


def train_one_symbol(
    args: argparse.Namespace,
    symbol: str,
) -> Path:
    """Train one symbol and return the path to the saved adapter directory."""
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint

    adapter_dir = args.checkpoint_dir / f"moirai2_{symbol}" / "finetuned-adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    if (
        args.skip_finetune
        or (adapter_dir / "adapter_config.json").exists()
    ):
        if not args.skip_finetune:
            print(f"  Adapter already exists at {adapter_dir}; reusing.", flush=True)
        return adapter_dir

    lora_cfg = LoraConfigArgs(
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    module = Moirai2Finetune(
        model_id=args.model_id,
        lora=lora_cfg,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        num_training_steps=args.num_steps,
        align_offset=args.align_offset,
    )
    module.audit()

    train_dl, val_dl = build_dataloaders(
        processed_dir=args.processed_dir,
        symbol=symbol,
        context_len=args.context_len,
        patch_size=module.patch_size,
        num_predict_token=module.num_predict_token,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=SEED,
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=str(args.checkpoint_dir / f"moirai2_{symbol}" / "lightning-ckpts"),
        filename="best-{step}-{val_loss:.4f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )

    trainer = L.Trainer(
        max_steps=args.num_steps,
        val_check_interval=args.val_check_interval,
        check_val_every_n_epoch=None,  # we step-based val
        log_every_n_steps=args.log_every_n_steps,
        accelerator="gpu" if "cuda" in args.device and torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_bf16_supported() else "32-true",
        enable_progress_bar=True,
        callbacks=[ckpt_cb],
        gradient_clip_val=1.0,
    )
    trainer.fit(module, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # Reload the best Lightning checkpoint (if any) before saving the adapter,
    # so the adapter on disk corresponds to the best val_loss step rather than
    # the final step.
    best_path = ckpt_cb.best_model_path
    if best_path:
        print(f"  Reloading best checkpoint: {best_path}", flush=True)
        module = Moirai2Finetune.load_from_checkpoint(best_path, strict=False)

    # Save PEFT adapter (small, ~5 MB) for later reload-and-merge.
    module.peft_model.save_pretrained(str(adapter_dir))
    print(f"  Saved adapter to {adapter_dir}", flush=True)
    return adapter_dir


def load_and_merge_adapter(
    adapter_dir: Path,
    model_id: str,
    device: str,
) -> torch.nn.Module:
    """Reload base + adapter, merge LoRA weights, return plain Moirai2Module."""
    from .lora_utils import _disable_peft_torchao_probe

    # PEFT re-probes torchao during adapter injection in from_pretrained; on
    # Colab the preinstalled torchao 0.10.0 raises instead of returning False.
    # Same workaround applied in attach_lora().
    _disable_peft_torchao_probe()

    from peft import PeftModel
    from uni2ts.model.moirai2 import Moirai2Module

    base = Moirai2Module.from_pretrained(model_id)
    base.eval()
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.eval()
    if "cuda" in device and torch.cuda.is_available():
        merged = merged.to(torch.device(device))
    return merged


def main() -> None:
    set_seed()

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tsfm/finetuned"))
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/tsfm/ft_checkpoints"),
    )
    parser.add_argument("--symbols", nargs="+", default=["NVDA"])
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)

    # Data / windowing
    parser.add_argument("--context-len", type=int, default=512, dest="context_len")
    parser.add_argument("--num-train-samples", type=int, default=5000)
    parser.add_argument("--num-val-samples", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)

    # Optimization
    parser.add_argument("--num-steps", type=int, default=1000, dest="num_steps")
    parser.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--val-check-interval", type=int, default=100)
    parser.add_argument("--log-every-n-steps", type=int, default=10)

    # LoRA
    parser.add_argument("--lora-r", type=int, default=8, dest="lora_r")
    parser.add_argument("--lora-alpha", type=int, default=16, dest="lora_alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, dest="lora_dropout")

    # Multi-token alignment (default established by verification step 5)
    parser.add_argument("--align-offset", type=int, default=1, dest="align_offset")

    # Inference
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument("--inference-batch-size", type=int, default=16,
                        dest="inference_batch_size")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-finetune", action="store_true", dest="skip_finetune")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing")
    args = parser.parse_args()

    for symbol in args.symbols:
        print(f"\n{'='*60}")
        print(f"Symbol: {symbol}")
        print(f"{'='*60}", flush=True)

        # Short-circuit before any model load if outputs already exist — saves
        # downloading base weights and re-merging adapters on resume runs.
        pred_path = (
            args.output_dir / "moirai2_lora" / "mid" / symbol / "predictions.parquet"
        )
        if args.skip_existing and pred_path.exists():
            print(f"  SKIP {symbol}: predictions already exist at {pred_path}", flush=True)
            continue

        adapter_dir = train_one_symbol(args, symbol)

        print("\n  Reloading and merging adapter for inference …", flush=True)
        merged_base = load_and_merge_adapter(adapter_dir, args.model_id, args.device)

        run_inference_for_symbol(
            merged_base_module=merged_base,
            processed_dir=args.processed_dir,
            symbol=symbol,
            output_dir=args.output_dir,
            checkpoint_dir=adapter_dir,
            context_len=args.context_len,
            stride=args.stride,
            batch_size=args.inference_batch_size,
            device=args.device,
            base_model_id=args.model_id,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            num_steps=args.num_steps,
            lr=args.lr,
            align_offset=args.align_offset,
            skip_existing=args.skip_existing,
        )

    print("\nAll symbols completed.", flush=True)


if __name__ == "__main__":
    main()
