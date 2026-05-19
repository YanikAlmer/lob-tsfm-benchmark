#!/usr/bin/env python3
"""
deep_model_stats.py — Export deep model parameter counts and hyperparameter table for the paper.

Does not load checkpoints or prediction data. Instantiates DeepModel once per architecture.

Usage (from project root):
  .venv311/bin/python scripts/deep_model_stats.py --output-dir results/evaluation

Requires PyTorch for deep_model_stats.csv (same env as train_deep.py).
deep_hyperparams.csv only needs pandas and uses constants kept in sync with train_deep.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Sync with train_deep.py when those defaults change.
_HORIZONS: list[int] = [10, 20, 50, 100, 1000]
_SEED: int = 42
_T_DEFAULT: int = 100

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))


def _count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def _input_shape_description(name: str, T: int) -> str:
    if name == "deeplob":
        return f"[B,1,{T},40]"
    if name == "deepof":
        return f"[B,1,{T},20]"
    if name == "deepvol":
        return f"[B,1,{T},10,2]"
    return "unknown"


def write_model_stats_csv(output_dir: Path, T: int) -> None:
    """Instantiate DeepModel per architecture; requires torch + train_deep."""
    try:
        import torch  # noqa: F401
    except ImportError as e:
        print(
            "deep_model_stats.csv requires PyTorch. Install torch (e.g. your .venv311) "
            f"or run on Colab: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    import pandas as pd

    from train_deep import DeepModel, _CNN_CLASSES  # noqa: E402

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sorted(_CNN_CLASSES.keys()):
        model = DeepModel(name)  # type: ignore[arg-type]
        n_tot, n_tr = _count_params(model)
        rows.append({
            "model": name,
            "n_params_total": n_tot,
            "n_params_trainable": n_tr,
            "input_shape": _input_shape_description(name, T),
        })
    path = output_dir / "deep_model_stats.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def write_hyperparams_csv(output_dir: Path, T: int) -> None:
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"hyperparameter": "T (lookback)", "value": str(T)},
        {"hyperparameter": "default_horizons", "value": ",".join(str(h) for h in _HORIZONS)},
        {"hyperparameter": "lstm_hidden", "value": "64"},
        {"hyperparameter": "inception_dropout", "value": "0.2"},
        {"hyperparameter": "spatial_dropout", "value": "0.2"},
        {"hyperparameter": "optimizer", "value": "Adam"},
        {"hyperparameter": "learning_rate", "value": "0.01"},
        {"hyperparameter": "adam_eps", "value": "1.0"},
        {"hyperparameter": "loss", "value": "CrossEntropyLoss"},
        {"hyperparameter": "default_batch_size", "value": "256"},
        {"hyperparameter": "default_epochs", "value": "50"},
        {"hyperparameter": "early_stop_patience", "value": "10"},
        {"hyperparameter": "seed", "value": str(_SEED)},
        {
            "hyperparameter": "train_stride_policy",
            "value": "stride_train = max(1, n_train_rows // max_train_windows)",
        },
        {
            "hyperparameter": "val_stride_policy",
            "value": "stride_val = max(1, n_val_rows // max_val_windows)",
        },
        {"hyperparameter": "default_max_train_windows", "value": "1000000"},
        {"hyperparameter": "default_max_val_windows", "value": "500000"},
    ]
    path = output_dir / "deep_hyperparams.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/evaluation"),
        help="Directory for deep_model_stats.csv and deep_hyperparams.csv",
    )
    parser.add_argument(
        "--T",
        type=int,
        default=_T_DEFAULT,
        help="Lookback length (for input_shape column only)",
    )
    parser.add_argument(
        "--hyperparams-only",
        action="store_true",
        help="Only write deep_hyperparams.csv (no PyTorch needed)",
    )
    args = parser.parse_args()
    write_hyperparams_csv(args.output_dir, args.T)
    if not args.hyperparams_only:
        write_model_stats_csv(args.output_dir, args.T)


if __name__ == "__main__":
    main()
