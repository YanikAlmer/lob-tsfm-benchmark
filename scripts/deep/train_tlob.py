#!/usr/bin/env python3
"""
train_tlob.py — Train TLOB on pre-built .npy files; emit per-horizon parquet
predictions in the standard schema.

Bypasses TLOB's Hydra-app + `LOBSTERDataBuilder` entirely. Assumes
`scripts/deep/convert_parquet_to_tlob.py` has already produced
`train.npy / val.npy / test.npy` + `meta_test.parquet` under
`{TLOB_NPY_DIR}/{SYMBOL}/`.

Patches applied at runtime (no source-file edits to TLOB):
  - `constants.LOBSTER_HORIZONS` extended to include 1000.
  - `preprocessing.lobster.lobster_load` rewritten to map h=1000 → tmp=1
    (so it reads col -1 = h=1000 from our .npy) and to use a dict-driven
    horizon→tmp table (fixing an upstream bug where the h=10 branch is
    an `if` instead of `elif`).

Output:
  `{OUTPUT_DIR}/{SYMBOL}/predictions_h{H}.parquet` — auto-discovered by
  scripts/evaluate.py via the `results/deep/{model}/{SYMBOL}/predictions_h*.parquet`
  glob pattern.

Schema: [ts_event, horizon, true_label, pred_class, pred_proba_0/1/2, date].
`pred_class` and `true_label` are written in the project's polarity convention
(0=down, 1=stationary, 2=up) — inverted from TLOB's internal convention before
write.

Usage (per (symbol, horizon)):
  python scripts/deep/train_tlob.py \\
    --tlob-npy-dir "/Volumes/Mom Drive/Bachelor-Thesis/tlob_npy" \\
    --output-dir   "results/deep/tlob" \\
    --symbol       NVDA \\
    --horizon      10 \\
    --tlob-repo    external/TLOB \\
    --seq-size     128 \\
    --batch-size   32 \\
    --max-epochs   50 \\
    --device       cuda
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SUPPORTED_HORIZONS: tuple[int, ...] = (10, 20, 50, 100, 1000)
# Label-polarity inverse remap: project = 2 - tlob (symmetric, same formula).
# Project: 0=down, 1=stat, 2=up.  TLOB: 0=up, 1=stat, 2=down.


def _patch_tlob_for_h1000(tlob_repo: Path) -> None:
    """Insert TLOB on sys.path, alias the lightning packages, and monkey-patch
    constants + lobster_load so horizon 1000 maps to label column -1 (the last
    of 5 in our .npy)."""
    repo_str = str(tlob_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    # TLOB is internally inconsistent about the Lightning package: its
    # preprocessing/dataset.py does `import pytorch_lightning as pl` while
    # models/engine.py does `from lightning import LightningModule`. Rather
    # than co-install two pip packages (conflict-prone on Colab), we install
    # only the unified `lightning` package and alias `pytorch_lightning` to
    # `lightning.pytorch` — identical API surface, and it guarantees both TLOB
    # modules resolve to the SAME underlying package version.
    import lightning.pytorch as _lp
    sys.modules["pytorch_lightning"] = _lp

    constants = importlib.import_module("constants")
    if 1000 not in getattr(constants, "LOBSTER_HORIZONS", []):
        constants.LOBSTER_HORIZONS = [10, 20, 50, 100, 1000]

    import torch

    horizon_to_tmp = {10: 5, 20: 4, 50: 3, 100: 2, 1000: 1}

    def lobster_load_patched(path, all_features, len_smooth, h, seq_size):
        if h not in horizon_to_tmp:
            raise ValueError(
                f"Patched lobster_load: unsupported horizon {h}. "
                f"Expected one of {sorted(horizon_to_tmp)}."
            )
        tmp = horizon_to_tmp[h]
        arr = np.load(path)
        labels = arr[seq_size - len_smooth:, -tmp]
        labels = labels[np.isfinite(labels)]
        labels = torch.from_numpy(labels).long()
        lob = arr[:, constants.LEN_ORDER:constants.LEN_ORDER + 40]
        if all_features:
            orders = arr[:, :constants.LEN_ORDER]
            x = torch.cat(
                (torch.from_numpy(lob).float(), torch.from_numpy(orders).float()),
                dim=1,
            )
        else:
            x = torch.from_numpy(lob).float()
        return x, labels

    lob_module = importlib.import_module("preprocessing.lobster")
    lob_module.lobster_load = lobster_load_patched

    print(f"  Patched TLOB at {repo_str}:", flush=True)
    print(f"    constants.LOBSTER_HORIZONS = {constants.LOBSTER_HORIZONS}", flush=True)
    print("    preprocessing.lobster.lobster_load → h=1000 supported", flush=True)


def _build_dataloaders(
    tlob_npy_dir: Path,
    symbol: str,
    horizon: int,
    seq_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[Any, Any, Any, int]:
    """Construct PyTorch DataLoaders by calling TLOB's lobster_load + Dataset.

    Returns (train_dl, val_dl, test_dl, num_features) — num_features is the LOB
    input width (40 for all_features=False), which TLOB's Engine needs.
    """
    import torch
    from preprocessing.dataset import Dataset
    from preprocessing.lobster import lobster_load
    import constants as cst

    paths = {sp: tlob_npy_dir / symbol / f"{sp}.npy" for sp in ("train", "val", "test")}
    for sp, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run convert_parquet_to_tlob.py for {symbol} first."
            )

    print(f"  Loading splits for h={horizon}, seq_size={seq_size} ...", flush=True)
    loaders: dict[str, Any] = {}
    num_features: int | None = None
    for sp in ("train", "val", "test"):
        x, y = lobster_load(
            str(paths[sp]),
            all_features=False,
            len_smooth=cst.LEN_SMOOTH,
            h=horizon,
            seq_size=seq_size,
        )
        if num_features is None:
            num_features = int(x.shape[1])
        ds = Dataset(x.numpy(), y.numpy(), seq_size)
        print(f"    {sp}: n_windows={len(ds):,}  x.shape={tuple(x.shape)}",
              flush=True)
        loaders[sp] = torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(sp == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(sp == "train"),
        )
    assert num_features is not None
    return loaders["train"], loaders["val"], loaders["test"], num_features


def _train_and_predict(
    tlob_npy_dir: Path,
    symbol: str,
    horizon: int,
    seq_size: int,
    batch_size: int,
    max_epochs: int,
    lr: float,
    num_workers: int,
    device: str,
    ckpt_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train TLOB, then run inference on the test set.

    Returns (pred_class_tlob_polarity[N], pred_proba_tlob_polarity[N, 3],
    true_label_tlob_polarity[N]) — all in TLOB's polarity. The caller is
    responsible for inverting to project polarity before parquet write.
    """
    import torch
    # TLOB's models/engine.py does `from lightning import LightningModule`, so
    # its Engine is a `lightning` (unified package) LightningModule — the
    # Trainer + callbacks must come from the SAME package. (TLOB's
    # preprocessing/dataset.py separately does `import pytorch_lightning` for
    # its own DataModule, which we don't use — but `pytorch_lightning` must
    # still be pip-installed for TLOB's modules to import at all.)
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping

    from models.engine import Engine  # type: ignore
    import constants as cst

    # L4/A100 have Tensor Cores; "high" enables TF32 for fp32 matmuls.
    # bf16-mixed already runs the heavy matmuls in bf16, but fp32 fallbacks
    # (norms, residuals) still benefit. ~1.5–2× free on L4.
    torch.set_float32_matmul_precision("high")

    train_dl, val_dl, test_dl, num_features = _build_dataloaders(
        tlob_npy_dir, symbol, horizon, seq_size, batch_size, num_workers,
    )

    # Engine signature (from TLOB run.py's TLOB instantiation block):
    #   model_type      — string ("TLOB"); run.py passes config.model.type.value
    #   experiment_type — plain string; engine.test_step compares against "TRAINING"
    #   optimizer       — plain string; configure_optimizers expects "Adam"/"SGD"/"Lion"
    #   dataset_type    — DatasetType enum; run.py passes the bare enum (no .value)
    #   num_features    — input width; run.py derives it as train_input.shape[1] (= 40
    #                     here, the LOB-only feature count for all_features=False)
    #   hidden_dim/num_layers left at Engine defaults (256/4) — TLOB is a baseline
    #   here, not the contribution, so its own Engine defaults are acceptable.
    print(f"  Building TLOB Engine (num_features={num_features}) ...", flush=True)
    engine = Engine(
        seq_size=seq_size,
        horizon=horizon,
        max_epochs=max_epochs,
        model_type="TLOB",
        is_wandb=False,
        experiment_type="TRAINING",
        lr=lr,
        optimizer="Adam",
        dir_ckpt=str(ckpt_dir),
        num_features=num_features,
        dataset_type=cst.DatasetType.LOBSTER,
        num_heads=8,
        is_sin_emb=True,
        len_test_dataloader=len(test_dl),
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"tlob_{symbol}_h{horizon}" + "-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    early_cb = EarlyStopping(monitor="val_loss", patience=3, min_delta=0.002)

    accelerator = "gpu" if "cuda" in device else "cpu"
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=max_epochs,
        precision="bf16-mixed" if accelerator == "gpu" else 32,
        callbacks=[checkpoint_cb, early_cb],
        enable_progress_bar=True,
        log_every_n_steps=50,
        check_val_every_n_epoch=1,
        # TLOB's Engine.on_validation_epoch_start unconditionally averages
        # self.train_losses; Lightning's pre-fit sanity check runs validation
        # before any training step, so the list is empty → ZeroDivisionError.
        num_sanity_val_steps=0,
        deterministic=False,
    )

    t0 = time.time()
    trainer.fit(engine, train_dataloaders=train_dl, val_dataloaders=val_dl)
    train_seconds = time.time() - t0
    print(f"  Training done in {train_seconds:.0f}s "
          f"(best ckpt: {checkpoint_cb.best_model_path})", flush=True)

    # Load best checkpoint for inference.
    best_ckpt = checkpoint_cb.best_model_path
    if best_ckpt:
        engine = Engine.load_from_checkpoint(best_ckpt)
    engine.eval()
    if accelerator == "gpu":
        engine = engine.to(device)

    print(f"  Running test inference ...", flush=True)
    all_logits: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    with torch.no_grad():
        for batch in test_dl:
            x, y = batch
            if accelerator == "gpu":
                x = x.to(device, non_blocking=True)
            logits = engine(x)  # [B, 3]
            all_logits.append(logits.float().cpu().numpy())
            all_true.append(y.numpy())
    logits_arr = np.concatenate(all_logits, axis=0)
    true_arr = np.concatenate(all_true, axis=0)
    proba_arr = _softmax(logits_arr)
    pred_arr = np.argmax(proba_arr, axis=1).astype(np.int8)
    return pred_arr, proba_arr.astype(np.float32), true_arr.astype(np.int8)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _invert_polarity_class(arr: np.ndarray) -> np.ndarray:
    """TLOB labels → project labels: both sides use 2 - x (symmetric)."""
    return (2 - arr).astype(arr.dtype)


def _invert_polarity_proba(proba: np.ndarray) -> np.ndarray:
    """Reverse the class axis: TLOB [up, stat, down] → project [down, stat, up]."""
    return proba[:, ::-1].copy()


def _load_test_meta(tlob_npy_dir: Path, symbol: str) -> pd.DataFrame:
    p = tlob_npy_dir / symbol / "meta_test.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing {p}. Re-run convert_parquet_to_tlob.py for {symbol}."
        )
    return pq.read_table(str(p)).to_pandas()


def _save_predictions_parquet(
    out_path: Path,
    pred_class_tlob: np.ndarray,
    pred_proba_tlob: np.ndarray,
    true_label_tlob: np.ndarray,
    test_meta: pd.DataFrame,
    horizon: int,
    seq_size: int,
    len_smooth: int,
) -> None:
    """Align TLOB's test predictions to ts_event/date from the sidecar metadata,
    invert label polarity, and write the standard predictions parquet.

    TLOB's lobster_load slices labels starting at row `seq_size - len_smooth`,
    THEN filters non-finite. So the i-th prediction corresponds to row
    `seq_size - len_smooth + i` in the .npy (skipping any np.inf rows). We
    need to apply the same slice + finite-filter to the sidecar metadata.
    """
    n_full = len(test_meta)
    start = seq_size - len_smooth
    if start < 0 or start >= n_full:
        raise ValueError(
            f"Invalid start={start} for n_full={n_full} (seq_size={seq_size}, "
            f"len_smooth={len_smooth})"
        )

    # Recover the per-row finite mask from the .npy. We saved labels with
    # np.inf for invalid rows; here we re-derive the same mask using the
    # corresponding horizon column.
    tlob_npy_path = test_meta.attrs.get("_tlob_npy_path")
    if tlob_npy_path is None:
        raise RuntimeError(
            "_load_test_meta should have annotated the dataframe with the "
            "test.npy path so we can derive the finite mask."
        )
    arr = np.load(tlob_npy_path)
    horizon_to_tmp = {10: 5, 20: 4, 50: 3, 100: 2, 1000: 1}
    tmp = horizon_to_tmp[horizon]
    raw_labels = arr[start:, -tmp]
    finite_mask = np.isfinite(raw_labels)
    kept_idx = np.where(finite_mask)[0] + start  # global row indices in test_meta

    if len(kept_idx) != len(pred_class_tlob):
        raise AssertionError(
            f"Row-count mismatch: kept_idx={len(kept_idx)} vs "
            f"predictions={len(pred_class_tlob)}. Likely a slicing bug — check "
            f"that the .npy at {tlob_npy_path} matches the test_meta."
        )

    aligned = test_meta.iloc[kept_idx].reset_index(drop=True)

    pred_class_proj = _invert_polarity_class(pred_class_tlob)
    true_label_proj = _invert_polarity_class(true_label_tlob)
    pred_proba_proj = _invert_polarity_proba(pred_proba_tlob)

    table = pa.table({
        "ts_event":     pa.array(aligned["ts_event"].to_numpy()),
        "horizon":      pa.array(np.full(len(aligned), horizon, dtype=np.int16)),
        "true_label":   pa.array(true_label_proj),
        "pred_class":   pa.array(pred_class_proj),
        "pred_proba_0": pa.array(pred_proba_proj[:, 0]),
        "pred_proba_1": pa.array(pred_proba_proj[:, 1]),
        "pred_proba_2": pa.array(pred_proba_proj[:, 2]),
        "date":         pa.array(aligned["date"].to_numpy()),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp_path), compression="snappy")
    tmp_path.rename(out_path)
    print(f"  Wrote {len(aligned):,} predictions → {out_path}", flush=True)


def _save_run_meta(
    out_dir: Path,
    symbol: str,
    horizon: int,
    seq_size: int,
    batch_size: int,
    max_epochs: int,
    lr: float,
    device: str,
    ckpt_dir: Path,
) -> None:
    meta = {
        "schema_version": "1",
        "model_name": "tlob",
        "symbol": symbol,
        "horizon": int(horizon),
        "seq_size": int(seq_size),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "lr": float(lr),
        "device": str(device),
        "all_features": False,
        "label_polarity": "predictions written in project polarity "
                          "(0=down, 1=stat, 2=up); inverted from TLOB internal "
                          "(0=up, 1=stat, 2=down) before write",
        "checkpoint_dir": str(ckpt_dir.resolve()),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / f"run_meta_h{horizon}.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tlob-npy-dir", type=Path, required=True,
                        help="Root dir produced by convert_parquet_to_tlob.py.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/deep/tlob"),
                        help="Root dir for per-symbol predictions parquet.")
    parser.add_argument("--symbol", type=str, required=True)
    parser.add_argument("--horizon", type=int, required=True,
                        choices=list(SUPPORTED_HORIZONS))
    parser.add_argument("--tlob-repo", type=Path, required=True,
                        help="Path to cloned LeonardoBerti00/TLOB repo.")
    parser.add_argument("--seq-size", type=int, default=128, dest="seq_size")
    parser.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    parser.add_argument("--max-epochs", type=int, default=50, dest="max_epochs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2, dest="num_workers")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ckpt-dir", type=Path,
                        default=Path("results/deep/checkpoints"), dest="ckpt_dir")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing")
    args = parser.parse_args()

    out_dir = args.output_dir / args.symbol
    out_path = out_dir / f"predictions_h{args.horizon}.parquet"
    if args.skip_existing and out_path.exists():
        print(f"SKIP {args.symbol} h={args.horizon} — {out_path} exists.", flush=True)
        return

    print(f"\n{'='*60}\nTLOB train+predict: {args.symbol} h={args.horizon}\n{'='*60}")
    _patch_tlob_for_h1000(args.tlob_repo)

    pred_arr, proba_arr, true_arr = _train_and_predict(
        tlob_npy_dir=args.tlob_npy_dir,
        symbol=args.symbol,
        horizon=args.horizon,
        seq_size=args.seq_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        lr=args.lr,
        num_workers=args.num_workers,
        device=args.device,
        ckpt_dir=args.ckpt_dir / f"tlob_{args.symbol}_h{args.horizon}",
    )

    test_meta = _load_test_meta(args.tlob_npy_dir, args.symbol)
    test_meta.attrs["_tlob_npy_path"] = str(
        (args.tlob_npy_dir / args.symbol / "test.npy").resolve()
    )

    # Need LEN_SMOOTH for the alignment math.
    import constants as cst  # already on path after _patch_tlob_for_h1000
    _save_predictions_parquet(
        out_path=out_path,
        pred_class_tlob=pred_arr,
        pred_proba_tlob=proba_arr,
        true_label_tlob=true_arr,
        test_meta=test_meta,
        horizon=args.horizon,
        seq_size=args.seq_size,
        len_smooth=cst.LEN_SMOOTH,
    )
    _save_run_meta(
        out_dir=out_dir,
        symbol=args.symbol,
        horizon=args.horizon,
        seq_size=args.seq_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        lr=args.lr,
        device=args.device,
        ckpt_dir=args.ckpt_dir / f"tlob_{args.symbol}_h{args.horizon}",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
