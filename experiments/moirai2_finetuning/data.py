"""Single-patch causal data pipeline for Moirai-2 LoRA fine-tuning.

Converts per-symbol LOB parquets into the six-tensor batch format that
``Moirai2Module.forward(training_mode=True)`` expects. We deliberately
bypass ``uni2ts.transform.*`` (the gluonts-style packing transforms) — for
univariate causal FT they add far more machinery than needed and make the
target-alignment logic harder to audit.

Tensor contract (all returned per window):

* ``target``         : (num_tokens, patch_size)  -- patches of mid_z
* ``observed_mask``  : (num_tokens, patch_size)  -- bool, mid is fully observed → ones
* ``sample_id``      : (num_tokens,)             -- long, one packed sample → ones
* ``time_id``        : (num_tokens,)             -- long, arange(num_tokens)
* ``variate_id``     : (num_tokens,)             -- long, univariate → zeros
* ``prediction_mask``: (num_tokens,)             -- bool, all zeros (see note)

``prediction_mask`` is intentionally all-zero: we are training the model in a
*causal* mode where every token sees its true patch as input, and the
multi-token output head at each position is supervised against the next K
patches. Setting any position to True would activate the learnable
[MASK]-token substitution inside ``Moirai2Module`` (intended for inference-
time masked-region prediction) — which is not the objective we want.

The per-k loss masking that excludes positions whose ``t+k+1`` shifted slot
leaves the sample boundary is done inside ``Moirai2Finetune._shared_step``,
not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ── Constants ────────────────────────────────────────────────────────────────
SIGNAL_COL: str = "mid"          # rolling-z-scored mid in this codebase (see CLAUDE-managed memory)
MIN_DAY_LEN_MARGIN: int = 64     # extra observations on top of (ctx + patch*K) so the sampler has room


def load_signal_series(
    processed_dir: Path,
    symbol: str,
    split: str,
    signal_col: str = SIGNAL_COL,
) -> list[np.ndarray]:
    """Load one z-scored series per trading day for the given split.

    Each trading day is one item to avoid cross-day contamination — the same
    convention used by ``scripts/tsfm/finetune_chronos2.py``.
    """
    parquet_path = Path(processed_dir) / symbol / "features_labels.parquet"
    df = pd.read_parquet(parquet_path, columns=["ts_event", signal_col, "split", "date"])
    df = df[df["split"] == split]

    series: list[np.ndarray] = []
    for _, day_df in df.groupby("date", sort=True):
        day_df = day_df.sort_values("ts_event")
        arr = day_df[signal_col].to_numpy(dtype=np.float32)
        # Replace NaN/Inf with 0 — z-scored signal should already be finite,
        # but the rolling-z warm-up rows at the start of training data can be NaN.
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        series.append(arr)
    return series


def filter_days_by_length(
    series: list[np.ndarray],
    min_len: int,
) -> list[np.ndarray]:
    """Drop trading days that are too short to host even one window."""
    return [s for s in series if len(s) >= min_len]


def window_to_tensors(
    window: np.ndarray,
    patch_size: int,
) -> dict[str, torch.Tensor]:
    """Convert a 1-D window of length ``num_tokens * patch_size`` into the
    six-tensor batch element (un-batched; shape is (num_tokens, ...) per key).
    """
    if window.ndim != 1:
        raise ValueError(f"window must be 1-D, got shape {window.shape}")
    if len(window) % patch_size != 0:
        raise ValueError(
            f"window length {len(window)} not divisible by patch_size {patch_size}"
        )
    num_tokens = len(window) // patch_size
    target = torch.from_numpy(window).float().view(num_tokens, patch_size)
    return {
        "target":          target,
        "observed_mask":   torch.ones(num_tokens, patch_size, dtype=torch.bool),
        "sample_id":       torch.ones(num_tokens, dtype=torch.long),
        "time_id":         torch.arange(num_tokens, dtype=torch.long),
        "variate_id":      torch.zeros(num_tokens, dtype=torch.long),
        "prediction_mask": torch.zeros(num_tokens, dtype=torch.bool),
    }


class Moirai2WindowDataset(Dataset):
    """Random (day, start) windows over a list of single-day series.

    Window length is ``context_len + patch_size * num_predict_token``, i.e.
    ``num_context_tokens + K`` tokens, so that token ``t`` (for
    ``t < num_context_tokens``) has K valid future patches to supervise against.
    The last K tokens of each window are excluded from the loss inside the
    Lightning module (their shifted targets fall outside the window).
    """

    def __init__(
        self,
        series: list[np.ndarray],
        context_len: int,
        patch_size: int,
        num_predict_token: int,
        num_samples: int,
        seed: int,
    ):
        if context_len % patch_size != 0:
            raise ValueError(
                f"context_len {context_len} not divisible by patch_size {patch_size}"
            )
        self.series = filter_days_by_length(
            series, min_len=context_len + patch_size * num_predict_token + MIN_DAY_LEN_MARGIN
        )
        if not self.series:
            raise ValueError(
                "No trading days long enough — check that the requested split has data "
                f"and that days are ≥ {context_len + patch_size * num_predict_token} samples."
            )
        self.context_len = context_len
        self.patch_size = patch_size
        self.num_predict_token = num_predict_token
        self.window_len = context_len + patch_size * num_predict_token
        self.num_samples = num_samples

        rng = np.random.default_rng(seed)
        # Precompute the (day_idx, start) pairs so __getitem__ is deterministic
        # and the dataset can be reused with shuffle=False in the DataLoader.
        day_indices = rng.integers(0, len(self.series), size=num_samples)
        starts = np.empty(num_samples, dtype=np.int64)
        for i, day_idx in enumerate(day_indices):
            max_start = len(self.series[day_idx]) - self.window_len
            starts[i] = rng.integers(0, max_start + 1) if max_start > 0 else 0
        self._index = list(zip(day_indices.tolist(), starts.tolist()))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        day_idx, start = self._index[idx]
        window = self.series[day_idx][start : start + self.window_len]
        return window_to_tensors(window, self.patch_size)


class Moirai2ValDataset(Dataset):
    """Deterministic windows: one window per trading day, taken from the tail
    of each day. Used for early-stopping / model-selection signals.
    """

    def __init__(
        self,
        series: list[np.ndarray],
        context_len: int,
        patch_size: int,
        num_predict_token: int,
        max_samples: int | None = None,
    ):
        self.context_len = context_len
        self.patch_size = patch_size
        self.num_predict_token = num_predict_token
        self.window_len = context_len + patch_size * num_predict_token
        usable = filter_days_by_length(series, min_len=self.window_len)
        if max_samples is not None:
            usable = usable[:max_samples]
        if not usable:
            raise ValueError("No trading days long enough for validation windows.")
        self._windows = [s[-self.window_len :] for s in usable]

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return window_to_tensors(self._windows[idx], self.patch_size)


def collate_windows(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack a list of single-window dicts into a batched dict with leading
    dimension B. All windows have identical (num_tokens, patch_size) shape, so
    stacking is unambiguous and no padding is needed.
    """
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}


def iter_inference_windows(
    series: np.ndarray,
    context_len: int,
    stride: int,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(start, context_window)`` pairs over a single test-day series.

    Used by ``inference.py`` to drive the GluonTS predictor in a rolling-origin
    fashion analogous to ``scripts/tsfm/run_tsfm.py``. The window is the raw
    context (length ``context_len``) — patching happens inside the predictor.
    """
    n = len(series)
    if n < context_len:
        return
    for start in range(0, n - context_len + 1, stride):
        yield start, series[start : start + context_len]
