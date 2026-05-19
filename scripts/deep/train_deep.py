#!/usr/bin/env python3
"""
train_deep.py — Train deepLOB, deepOF, deepVOL on processed LOB Parquet data.

Architecture matches lorenzolucchese/deepOBs (Paper 1) exactly, ported to PyTorch.
One model per (symbol, horizon). Independent experiments per the paper's methodology.

Usage (from project root, using the Python 3.11 venv):
  .venv311/bin/python scripts/train_deep.py \\
    --processed-dir "/Volumes/Mom Drive/Bachelor-Thesis/processed" \\
    --output-dir    "results/deep" \\
    --models        deeplob deepof deepvol \\
    --symbols       NVDA AMZN ARM DDOG TEAM SNPS \\
    --horizons      10 20 30 50 100 200 300 500 1000 \\
    --max-train-windows 5000000 \\
    --batch-size    256 \\
    --epochs        50 \\
    --patience      10 \\
    --device        mps

Quick verification:
  .venv311/bin/python scripts/train_deep.py \\
    --models deeplob --symbols ARM --horizons 10 \\
    --max-train-windows 100000 --epochs 3 --patience 3 --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Constants ──────────────────────────────────────────────────────────────────

HORIZONS: list[int] = [10, 20, 50, 100, 1000]
T_DEFAULT: int = 100          # sequence length
PRICE_LEVELS: int = 10
SEED: int = 42


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

ModelName = Literal["deeplob", "deepof", "deepvol"]

# ── Section 1: Feature construction ───────────────────────────────────────────

# Columns needed per model — ordered as they appear in the Parquet
_LOB_COLS: list[str] = (
    [f"ask_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_sz_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_px_z_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_sz_z_{i}" for i in range(PRICE_LEVELS)]
)
_OF_COLS: list[str] = (
    [f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]
    + [f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]
)
_VOL_COLS: list[str] = (
    [f"bid_vol_{i}" for i in range(PRICE_LEVELS)]
    + [f"ask_vol_{i}" for i in range(PRICE_LEVELS)]
)

MODEL_FEATURE_COLS: dict[str, list[str]] = {
    "deeplob": _LOB_COLS,
    "deepof":  _OF_COLS,
    "deepvol": _VOL_COLS,
}


def build_feature_matrix(df: pd.DataFrame, model_name: ModelName) -> np.ndarray:
    """Return [N, n_features] array in the paper's interleaved ordering.

    deepLOB: for each level i: [ask_px_z_i, ask_sz_z_i, bid_px_z_i, bid_sz_z_i]
             → shape [N, 40]
    deepOF:  for each level i: [ask_ofi_i, bid_ofi_i]
             → shape [N, 20]
    deepVOL: for each dist d (0=best): [bid_vol_{9-d}, ask_vol_d]
             → shape [N, 20]  (will be reshaped to [T,10,2] in __getitem__)
    """
    if model_name == "deeplob":
        ask_px = df[[f"ask_px_z_{i}" for i in range(PRICE_LEVELS)]].values  # [N, 10]
        ask_sz = df[[f"ask_sz_z_{i}" for i in range(PRICE_LEVELS)]].values
        bid_px = df[[f"bid_px_z_{i}" for i in range(PRICE_LEVELS)]].values
        bid_sz = df[[f"bid_sz_z_{i}" for i in range(PRICE_LEVELS)]].values
        # Interleave: for each level i → 4 features
        out = np.empty((len(df), 4 * PRICE_LEVELS), dtype=np.float32)
        for i in range(PRICE_LEVELS):
            out[:, 4*i+0] = ask_px[:, i]
            out[:, 4*i+1] = ask_sz[:, i]
            out[:, 4*i+2] = bid_px[:, i]
            out[:, 4*i+3] = bid_sz[:, i]
        return out

    if model_name == "deepof":
        ask_ofi = df[[f"ask_ofi_{i}" for i in range(PRICE_LEVELS)]].values  # [N, 10]
        bid_ofi = df[[f"bid_ofi_{i}" for i in range(PRICE_LEVELS)]].values
        # Interleave: for each level i → [ask_ofi_i, bid_ofi_i]
        out = np.empty((len(df), 2 * PRICE_LEVELS), dtype=np.float32)
        for i in range(PRICE_LEVELS):
            out[:, 2*i+0] = ask_ofi[:, i]
            out[:, 2*i+1] = bid_ofi[:, i]
        return out

    if model_name == "deepvol":
        bid_vol = df[[f"bid_vol_{i}" for i in range(PRICE_LEVELS)]].values  # [N, 10]  far→near
        ask_vol = df[[f"ask_vol_{i}" for i in range(PRICE_LEVELS)]].values  # [N, 10]  near→far
        # For each dist d (0=best bid/ask): [bid_vol_{9-d}, ask_vol_d]
        # bid_vol_{9-d}: reversed bid (near→far), ask_vol_d: ask (near→far)
        out = np.empty((len(df), 2 * PRICE_LEVELS), dtype=np.float32)
        for d in range(PRICE_LEVELS):
            out[:, 2*d+0] = bid_vol[:, 9 - d]   # best bid → farthest bid
            out[:, 2*d+1] = ask_vol[:, d]        # best ask → farthest ask
        return out

    raise ValueError(f"Unknown model: {model_name}")


# ── Section 2: Symbol metadata and Dataset ────────────────────────────────────

from dataclasses import dataclass, field


@dataclass
class SymbolMeta:
    """Pre-read metadata for one symbol — shared across all (horizon, split) datasets.

    Loaded once per symbol to avoid repeated full-file reads.
    """
    parquet_path: Path
    rg_offsets: np.ndarray                     # [n_rg+1] cumulative row counts
    split_arr: np.ndarray                      # [N] object array: "train"/"val"/"test"
    date_arr: np.ndarray                       # [N] object array: "YYYYMMDD"
    label_arrs: dict[int, np.ndarray]          # horizon → [N] int8 array
    # day_groups[split][date] = sorted global row indices for that day
    day_groups: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def load_symbol_meta(parquet_path: Path, horizons: list[int]) -> SymbolMeta:
    """Read metadata for one symbol in a single file pass.

    Reads: split, date, label_h for each horizon h.
    Builds day_groups (split → date → global indices) using pandas groupby —
    fast for string columns (~0.7s for ARM vs ~22s with numpy unique/where).
    """
    label_cols = [f"label_{h}" for h in horizons]
    cols_to_read = ["split", "date"] + label_cols

    pf = pq.ParquetFile(str(parquet_path))
    rg_sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
    rg_offsets = np.cumsum([0] + rg_sizes, dtype=np.int64)

    meta_df = pf.read(columns=cols_to_read).to_pandas()

    split_arr = meta_df["split"].values
    date_arr  = meta_df["date"].values
    label_arrs = {h: meta_df[f"label_{h}"].values for h in horizons}

    # Build day groups via pandas groupby — much faster than np.unique + np.where
    idx_arr = np.arange(len(meta_df), dtype=np.int64)
    tmp = pd.DataFrame({"split": split_arr, "date": date_arr, "_i": idx_arr})
    day_groups: dict[str, dict[str, np.ndarray]] = {}
    for (sp, dt), grp in tmp.groupby(["split", "date"], sort=False):
        if sp not in day_groups:
            day_groups[sp] = {}
        day_groups[sp][dt] = grp["_i"].values  # sorted (they come in order)

    return SymbolMeta(
        parquet_path=parquet_path,
        rg_offsets=rg_offsets,
        split_arr=split_arr,
        date_arr=date_arr,
        label_arrs=label_arrs,
        day_groups=day_groups,
    )


def _build_window_index(
    day_groups: dict[str, np.ndarray],  # date → global_indices for this split
    label_arr: np.ndarray,
    rg_offsets: np.ndarray,
    T: int,
    stride: int,
) -> np.ndarray:
    """Build [N, 2] int32 array of (rg_idx, local_row) for a given split.

    Returns a compact numpy array instead of a Python list-of-tuples to keep
    memory manageable for very large test sets (25M+ windows).
    """
    chunks: list[np.ndarray] = []

    for day_global in day_groups.values():
        n_day = len(day_global)
        if n_day <= T:
            continue
        pos = np.arange(T, n_day, stride, dtype=np.int64)
        g = day_global[pos]
        mask = np.isin(label_arr[g], [0, 1, 2])
        g = g[mask]
        if len(g):
            chunks.append(g)

    if not chunks:
        return np.empty((0, 2), dtype=np.int32)

    g = np.concatenate(chunks)
    rg_idx_arr    = np.searchsorted(rg_offsets[1:], g, side="right").astype(np.int32)
    local_row_arr = (g - rg_offsets[rg_idx_arr]).astype(np.int32)

    # Drop windows whose T-row lookback crosses a row-group boundary.
    valid = local_row_arr >= T
    rg_idx_arr = rg_idx_arr[valid]
    local_row_arr = local_row_arr[valid]

    return np.column_stack([rg_idx_arr, local_row_arr])


class LOBDataset(Dataset):
    """Sliding-window dataset over processed LOB Parquet, day-boundary safe.

    Requires pre-read SymbolMeta to avoid repeated file scans.
    Feature columns are loaded row-group-by-row-group on demand during training.
    """

    def __init__(
        self,
        meta: SymbolMeta,
        horizon: int,
        model_name: ModelName,
        split: str,
        T: int = T_DEFAULT,
        stride: int = 1,
        cache_all: bool = False,
    ):
        self.parquet_path = meta.parquet_path
        self.horizon = horizon
        self.model_name = model_name
        self.split = split
        self.T = T
        self.stride = stride
        self.label_col = f"label_{horizon}"
        # Columns to load during __getitem__
        self.cols = (
            ["ts_event", "date", self.label_col]
            + MODEL_FEATURE_COLS[model_name]
        )

        self._rg_offsets = meta.rg_offsets

        day_groups_for_split = meta.day_groups.get(split, {})
        self._index = _build_window_index(
            day_groups_for_split,
            meta.label_arrs[horizon],
            meta.rg_offsets,
            T,
            stride,
        )

        # Lazy file handle + feature cache (one row group at a time)
        self._pf = None
        self._cache_rg_idx = -1
        self._cache_features = None
        self._cache_labels = None
        self._cache_ts = None
        self._cache_date = None

        # Persistent multi-RG cache (enabled with cache_all=True)
        self._cache_all = cache_all
        self._rg_store: dict = {}

    def __len__(self) -> int:
        return len(self._index)

    def _load_rg(self, rg_idx: int) -> None:
        """Load a row group into the cache."""
        if self._cache_rg_idx == rg_idx:
            return
        if self._cache_all and rg_idx in self._rg_store:
            (self._cache_features, self._cache_labels,
             self._cache_ts, self._cache_date) = self._rg_store[rg_idx]
            self._cache_rg_idx = rg_idx
            return
        if self._pf is None:
            self._pf = pq.ParquetFile(str(self.parquet_path))
        rg_df = self._pf.read_row_group(rg_idx, columns=self.cols).to_pandas()
        self._cache_features = build_feature_matrix(rg_df, self.model_name)
        self._cache_labels = rg_df[self.label_col].values.astype(np.int64)
        self._cache_ts = rg_df["ts_event"].values
        self._cache_date = rg_df["date"].values
        self._cache_rg_idx = rg_idx
        if self._cache_all:
            self._rg_store[rg_idx] = (
                self._cache_features, self._cache_labels,
                self._cache_ts, self._cache_date,
            )

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rg_idx, local_row = self._index[idx]
        self._load_rg(rg_idx)

        window = self._cache_features[local_row - self.T : local_row]  # [T, n_feats]
        label = int(self._cache_labels[local_row])

        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

        if self.model_name == "deepvol":
            max_val = np.abs(window).max()
            if max_val > 0:
                window = window / max_val
            # [T, 20] → [T, 10, 2] → add channel → [1, T, 10, 2]
            t = torch.from_numpy(window.reshape(self.T, PRICE_LEVELS, 2)).unsqueeze(0)
        else:
            # [T, feats] → [1, T, feats]
            t = torch.from_numpy(window).unsqueeze(0)

        return t, label


# ── Section 3: Model architecture ─────────────────────────────────────────────

class SpatialDropout1D(nn.Module):
    """Dropout with the same mask across the time dimension.

    Mirrors Keras Dropout(noise_shape=(None, 1, N)), which drops entire
    feature channels uniformly across all time steps.
    Input: [B, T, N]
    """
    def __init__(self, p: float = 0.2):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        # mask shape [B, 1, N] broadcast over T
        mask = torch.ones(x.size(0), 1, x.size(2), device=x.device)
        mask = F.dropout(mask, p=self.p, training=True) * (1.0 - self.p)
        return x * mask


class InceptionModule(nn.Module):
    """Inception module shared across all three deep* models.

    Input:  [B, 32, T, 1]
    Output: [B, T, 192]   (after permute + spatial dropout)
    """
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        in_ch = 32

        # Branch 1: 1×1 → 3×1
        self.b1_1 = nn.Conv2d(in_ch, 64, (1, 1))
        self.b1_2 = nn.Conv2d(64, 64, (3, 1), padding="same")
        self.b1_bn = nn.BatchNorm2d(64, momentum=0.4)

        # Branch 2: 1×1 → 5×1
        self.b2_1 = nn.Conv2d(in_ch, 64, (1, 1))
        self.b2_2 = nn.Conv2d(64, 64, (5, 1), padding="same")
        self.b2_bn = nn.BatchNorm2d(64, momentum=0.4)

        # Branch 3: MaxPool → 1×1
        self.b3_pool = nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0))
        self.b3_1    = nn.Conv2d(in_ch, 64, (1, 1))
        self.b3_bn   = nn.BatchNorm2d(64, momentum=0.4)

        self.act   = nn.LeakyReLU(0.01, inplace=True)
        self.drop  = SpatialDropout1D(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 32, T, 1]
        b1 = self.b1_bn(self.act(self.b1_2(self.act(self.b1_1(x)))))
        b2 = self.b2_bn(self.act(self.b2_2(self.act(self.b2_1(x)))))
        b3 = self.b3_bn(self.act(self.b3_1(self.b3_pool(x))))

        out = torch.cat([b1, b2, b3], dim=1)  # [B, 192, T, 1]
        out = out.squeeze(-1).permute(0, 2, 1)  # [B, T, 192]
        out = self.drop(out)
        return out


def _lrelu_block(in_ch: int, out_ch: int, kernel: tuple[int, int],
                 stride=(1, 1), padding=(0, 0)) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding),
        nn.LeakyReLU(0.01, inplace=True),
    )


class DeepLOBCNN(nn.Module):
    """deepLOB CNN backbone.  Input [B,1,T,40] → [B,32,T,1]"""

    def __init__(self):
        super().__init__()
        a = nn.LeakyReLU(0.01, inplace=True)

        # Block 1: [B,1,T,40] → [B,32,T,20]
        self.block1 = nn.Sequential(
            nn.Conv2d(1,  32, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )
        # Block 2: [B,32,T,20] → [B,32,T,10]
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )
        # Block 3: [B,32,T,10] → [B,32,T,1]
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 10)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block3(self.block2(self.block1(x)))


class DeepOFCNN(nn.Module):
    """deepOF CNN backbone.  Input [B,1,T,20] → [B,32,T,1]"""

    def __init__(self):
        super().__init__()
        # Block 1: [B,1,T,20] → [B,32,T,10]
        self.block1 = nn.Sequential(
            nn.Conv2d(1,  32, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )
        # Block 3: [B,32,T,10] → [B,32,T,1]
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 10)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block3(self.block1(x))


class DeepVOLCNN(nn.Module):
    """deepVOL CNN backbone.  Input [B,1,T,10,2] → [B,32,T,1]

    Adapted for W=10 LOB levels (paper used W=40 tick-level volumes).
    Conv3d(1→32,(1,2,2)) collapses the bid/ask dimension and combines
    adjacent price levels, outputting [B,32,T,9,1] → squeeze → [B,32,T,9].
    Block 3 then collapses the 9 spatial positions to 1.
    """

    def __init__(self):
        super().__init__()
        # 3D conv: [B,1,T,10,2] → [B,32,T,9,1]
        self.conv3d = nn.Conv3d(1, 32, (1, 2, 2))

        # 2D convs after reshape to [B,32,T,9]
        self.post3d = nn.Sequential(
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )
        # Block 3: [B,32,T,9] → [B,32,T,1]
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, (1, 9)), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, (4, 1), padding="same"), nn.LeakyReLU(0.01, inplace=True),
            nn.BatchNorm2d(32, momentum=0.4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T, 10, 2]
        out = self.conv3d(x)          # [B, 32, T, 9, 1]
        out = out.squeeze(-1)         # [B, 32, T, 9]
        out = self.post3d(out)        # [B, 32, T, 9]
        out = self.block3(out)        # [B, 32, T, 1]
        return out


_CNN_CLASSES: dict[str, type[nn.Module]] = {
    "deeplob": DeepLOBCNN,
    "deepof":  DeepOFCNN,
    "deepvol": DeepVOLCNN,
}


class DeepModel(nn.Module):
    """Full deepLOB / deepOF / deepVOL model.

    CNN backbone → Inception module → LSTM(64) → Linear(3).
    Output: logits [B, 3] (pass through CrossEntropyLoss for training,
    softmax for inference).
    """

    def __init__(self, model_name: ModelName, lstm_units: int = 64):
        super().__init__()
        self.model_name = model_name
        self.cnn = _CNN_CLASSES[model_name]()
        self.inception = InceptionModule(dropout=0.2)
        self.lstm = nn.LSTM(input_size=192, hidden_size=lstm_units, batch_first=True)
        self.fc = nn.Linear(lstm_units, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnn_out = self.cnn(x)            # [B, 32, T, 1]
        inc_out = self.inception(cnn_out)  # [B, T, 192]
        _, (h_n, _) = self.lstm(inc_out)   # h_n: [1, B, 64]
        logits = self.fc(h_n.squeeze(0))   # [B, 3]
        return logits


# ── Section 4: Training and evaluation ────────────────────────────────────────


class RGGroupedSampler(torch.utils.data.Sampler):
    """Sampler that groups windows by row-group to minimise external-drive I/O.

    With shuffle=True: the order of row-groups is randomised each epoch, and
    windows within each row-group are also shuffled.  This provides approximate
    stochasticity for SGD while reading each row-group at most ONCE per epoch
    (instead of O(n_windows) reads when using the default RandomSampler).

    Net disk reads per epoch = number of unique row-groups (= trading days for
    symbols stored one day per row-group).
    """

    def __init__(self, index: np.ndarray, shuffle: bool = True) -> None:
        # index: [N, 2] int32 array — col 0 = rg_idx, col 1 = local_row
        # Build groups via stable argsort on rg_idx column (avoids 25M+ Python-loop)
        rg_col = index[:, 0]
        order = np.argsort(rg_col, kind="mergesort")
        sorted_rg = rg_col[order]
        splits = np.where(np.diff(sorted_rg) != 0)[0] + 1
        self._group_arrays: list[np.ndarray] = np.split(order, splits)
        self._shuffle = shuffle
        self._n = len(index)

    def __len__(self) -> int:
        return self._n

    def __iter__(self):
        groups = list(range(len(self._group_arrays)))
        if self._shuffle:
            np.random.shuffle(groups)
        for gi in groups:
            items = self._group_arrays[gi]
            if self._shuffle:
                items = items.copy()
                np.random.shuffle(items)
            yield from items.tolist()


class TrainRunStats(NamedTuple):
    """Returned by train_one_model for paper-facing logs (training curves, metadata)."""

    best_val_loss: float
    history: list[dict]
    best_epoch: int
    epochs_run: int
    wall_time_s: float


def _git_head_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return ""


def _count_model_params(model: nn.Module) -> tuple[int, int]:
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(n_total), int(n_train)


# NOTE(paper-evaluation):
# The training_history_h{H}.csv and run_metadata_h{H}.json writers below are only
# invoked after NEW training runs. Previously completed (model, symbol, horizon)
# combos (e.g. deeplob/ARM h=10 trained before this logging existed) do not get
# these files retroactively; evaluate.py aggregates them when present and tolerates
# missing files. Re-run a combo only if you need its training curve in the paper.


def _write_training_history_csv(
    output_dir: Path,
    model_name: ModelName,
    symbol: str,
    horizon: int,
    stats: TrainRunStats,
) -> None:
    out_dir = output_dir / model_name / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"training_history_h{horizon}.csv"
    try:
        pd.DataFrame(stats.history).to_csv(path, index=False)
        print(f"  Saved training history → {path}", flush=True)
    except Exception as e:
        print(f"  WARNING: could not write training history: {e}", flush=True)


def _write_run_metadata_json(
    output_dir: Path,
    model_name: ModelName,
    symbol: str,
    horizon: int,
    stats: TrainRunStats,
    model: DeepModel,
    *,
    batch_size: int,
    lr: float,
    eps: float,
    T: int,
    stride_train: int,
    stride_val: int,
    max_train_windows: int,
    max_val_windows: int,
    n_train_windows: int,
    n_val_windows: int,
    n_test_windows: int,
    seed: int,
    device: torch.device,
    patience: int,
    epochs_max: int,
) -> None:
    out_dir = output_dir / model_name / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_metadata_h{horizon}.json"
    repo_root = Path(__file__).resolve().parent.parent
    n_tot, n_tr = _count_model_params(model)
    payload = {
        "model": model_name,
        "symbol": symbol,
        "horizon": horizon,
        "wall_time_s": stats.wall_time_s,
        "epochs_run": stats.epochs_run,
        "epochs_max": epochs_max,
        "best_epoch": stats.best_epoch,
        "best_val_loss": stats.best_val_loss,
        "early_stop_patience": patience,
        "n_params_total": n_tot,
        "n_params_trainable": n_tr,
        "batch_size": batch_size,
        "lr": lr,
        "eps": eps,
        "T": T,
        "stride_train": stride_train,
        "stride_val": stride_val,
        "max_train_windows": max_train_windows,
        "max_val_windows": max_val_windows,
        "n_train_windows": n_train_windows,
        "n_val_windows": n_val_windows,
        "n_test_windows": n_test_windows,
        "seed": seed,
        "device": str(device),
        "loss": "CrossEntropyLoss",
        "optimizer": "Adam",
        "git_sha": _git_head_sha(repo_root),
    }
    try:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Saved run metadata → {path}", flush=True)
    except Exception as e:
        print(f"  WARNING: could not write run metadata: {e}", flush=True)


def train_one_model(
    model: DeepModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    checkpoint_path: Path,
    epochs: int,
    patience: int,
    device: torch.device,
    symbol: str,
    horizon: int,
) -> TrainRunStats:
    """Train model with early stopping. Returns stats for paper-facing logs."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, eps=1.0)
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    t0 = time.time()
    history: list[dict] = []
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch_x)
                loss = criterion(logits.float(), batch_y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(batch_y)
            train_correct += (logits.argmax(1) == batch_y).sum().item()
            train_total += len(batch_y)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.inference_mode():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                logits = model(batch_x)
                loss = criterion(logits.float(), batch_y)
                val_loss += loss.item() * len(batch_y)
                val_correct += (logits.argmax(1) == batch_y).sum().item()
                val_total += len(batch_y)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:3d}/{epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  "
            f"({elapsed:.0f}s)",
            flush=True,
        )

        saved_checkpoint = False
        if math.isnan(val_loss):
            no_improve += 1
        elif val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), str(checkpoint_path))
            saved_checkpoint = True
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (patience={patience})", flush=True)
                break

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "elapsed_s": elapsed,
            "saved_checkpoint": saved_checkpoint,
        })

    wall_time_s = time.time() - t0
    return TrainRunStats(
        best_val_loss=best_val_loss,
        history=history,
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        wall_time_s=wall_time_s,
    )


def evaluate_model(
    model: DeepModel,
    test_dataset: LOBDataset,
    batch_size: int,
    device: torch.device,
    symbol: str,
    horizon: int,
    model_name: ModelName,
    output_dir: Path,
) -> None:
    """Run inference on test set and save results to predictions_h{horizon}.parquet.

    Uses num_workers=0 and pre-allocated numpy arrays to stay within Colab
    RAM limits for very large test sets (AMZN: 25M+ windows).
    """
    out_dir = output_dir / model_name / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"predictions_h{horizon}.parquet"

    _nw = 2 if device.type == "cuda" else 0
    _use_amp = device.type == "cuda"
    test_sampler = RGGroupedSampler(test_dataset._index, shuffle=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        sampler=test_sampler,
        num_workers=_nw,
        pin_memory=_use_amp,
        persistent_workers=(_nw > 0),
        prefetch_factor=(4 if _nw > 0 else None),
    )

    n = len(test_dataset)
    all_preds = np.empty(n, dtype=np.int8)
    all_true  = np.empty(n, dtype=np.int8)
    all_proba = np.empty((n, 3), dtype=np.float32)

    model.eval()
    offset = 0
    with torch.inference_mode(), \
         torch.autocast(device_type=device.type, dtype=torch.float16, enabled=_use_amp):
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            logits = model(batch_x)
            proba = F.softmax(logits.float(), dim=1).cpu().numpy()
            preds = logits.argmax(1).cpu().numpy()
            bs = len(batch_y)
            all_preds[offset:offset+bs] = preds
            all_true[offset:offset+bs]  = batch_y.numpy()
            all_proba[offset:offset+bs] = proba
            offset += bs

    # Collect ts_event and date, vectorised per row-group.
    # Reconstruct sampler order (sorted by rg_idx, stable) to match
    # the prediction order above.
    rg_col = test_dataset._index[:, 0]
    sort_order = np.argsort(rg_col, kind="mergesort")
    ordered_index = test_dataset._index[sort_order]  # [N, 2]

    ts_events = np.empty(n, dtype="datetime64[ns]")
    dates_arr = np.empty(n, dtype=object)

    pf = pq.ParquetFile(str(test_dataset.parquet_path))
    splits = np.where(np.diff(ordered_index[:, 0]) != 0)[0] + 1
    groups = np.split(np.arange(n), splits)
    rg_indices = ordered_index[np.concatenate([[0], splits]), 0]

    for gi, rg_idx in enumerate(rg_indices):
        positions = groups[gi]
        local_rows = ordered_index[positions, 1]
        rg_df = pf.read_row_group(int(rg_idx), columns=["ts_event", "date"]).to_pandas()
        ts_events[positions] = rg_df["ts_event"].values[local_rows]
        dates_arr[positions] = rg_df["date"].values[local_rows].astype(str)

    table = pa.table({
        "ts_event":     pa.array(ts_events),
        "horizon":      pa.array(np.full(n, horizon, dtype=np.int16)),
        "true_label":   pa.array(all_true),
        "pred_class":   pa.array(all_preds),
        "pred_proba_0": pa.array(all_proba[:, 0]),
        "pred_proba_1": pa.array(all_proba[:, 1]),
        "pred_proba_2": pa.array(all_proba[:, 2]),
        "date":         pa.array(dates_arr),
        "split":        pa.array(np.full(n, "test", dtype=object)),
    })

    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp_path), compression="snappy")
    tmp_path.rename(out_path)

    print(f"  Saved {n:,} predictions → {out_path}", flush=True)


# ── Section 5: Entry point ─────────────────────────────────────────────────────

def main() -> None:
    set_seed()

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--processed-dir", type=Path, required=True,
                        help="Root of process_lob.py output (contains {SYMBOL}/ subdirs).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/deep"),
                        help="Root for output predictions and checkpoints.")
    parser.add_argument("--models", nargs="+", default=list(_CNN_CLASSES.keys()),
                        choices=list(_CNN_CLASSES.keys()))
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="Symbols to train (default: all subdirs in processed-dir).")
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    parser.add_argument("--max-train-windows", type=int, default=1_000_000,
                        dest="max_train_windows",
                        help="Cap total training windows per (symbol, model, horizon).")
    parser.add_argument("--max-val-windows", type=int, default=500_000,
                        dest="max_val_windows",
                        help="Cap validation windows per (symbol, model, horizon). "
                             "Prevents unbounded val sets when val stride collapses to 1.")
    parser.add_argument("--compile", action="store_true",
                        help="Compile model with torch.compile (reduce-overhead mode). "
                             "Adds ~30s warm-up on first run; Triton kernels are cached for subsequent runs.")
    parser.add_argument("--cache-dataset", action="store_true", dest="cache_dataset",
                        help="Cache all row groups in worker RAM across epochs. "
                             "Eliminates Drive I/O from epoch 2 onwards. "
                             "Safe with 12 GB RAM for ARM/DDOG/TEAM/SNPS; use 51 GB option for NVDA/AMZN.")
    parser.add_argument("--T", type=int, default=T_DEFAULT,
                        help="Look-back window length (default 100).")
    parser.add_argument("--batch-size", type=int, default=256, dest="batch_size")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip (model, symbol, horizon) if checkpoint already exists.")
    args = parser.parse_args()

    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    if args.symbols is None:
        args.symbols = sorted(d.name for d in args.processed_dir.iterdir() if d.is_dir())

    print(f"Symbols:  {args.symbols}")
    print(f"Models:   {args.models}")
    print(f"Horizons: {args.horizons}")
    print(f"Device:   {device}")

    ckpt_dir = args.output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        for symbol in args.symbols:
            parquet_path = args.processed_dir / symbol / "features_labels.parquet"
            if not parquet_path.exists():
                print(f"  SKIP {symbol}: {parquet_path} not found", flush=True)
                continue

            print(f"\n{'='*60}")
            print(f"Model={model_name}  Symbol={symbol}")

            # Load all metadata once per symbol (split, date, all label cols)
            print("  Loading symbol metadata...", flush=True)
            meta = load_symbol_meta(parquet_path, args.horizons)

            # Auto-calibrate stride from pre-read split array
            total_train = int((meta.split_arr == "train").sum())
            stride = max(1, total_train // args.max_train_windows)
            print(f"  Train rows={total_train:,}  stride={stride}  (max_windows={args.max_train_windows:,})")

            # Limit workers for very large symbols to avoid OOM when forking.
            # Each worker inherits the parent's meta arrays; at 50M+ rows the
            # split/date/label arrays alone can exceed available RAM × n_workers.
            _nw = 0 if total_train > 50_000_000 else (2 if device.type == "cuda" else 0)

            for horizon in args.horizons:
                ckpt_path = ckpt_dir / f"{model_name}_{symbol}_h{horizon}.pt"

                if args.skip_existing and ckpt_path.exists():
                    pred_path = args.output_dir / model_name / symbol / f"predictions_h{horizon}.parquet"
                    if pred_path.exists():
                        print(f"  SKIP h={horizon} (already done)", flush=True)
                        continue

                print(f"\n── h={horizon} ────────────────────────────────", flush=True)

                # If checkpoint exists but predictions are missing, skip
                # training and jump straight to evaluation.
                eval_only = args.skip_existing and ckpt_path.exists()
                train_stats: TrainRunStats | None = None
                val_stride = 1
                n_train_windows = 0
                n_val_windows = 0

                if not eval_only:
                    # ── Build datasets ────────────────────────────────────
                    print("  Building train dataset...", flush=True)
                    train_ds = LOBDataset(meta, horizon, model_name,
                                          "train", T=args.T, stride=stride,
                                          cache_all=args.cache_dataset)
                    print(f"  Train windows: {len(train_ds):,}")

                    if len(train_ds) == 0:
                        print("  No training data — skipping.", flush=True)
                        continue

                    print("  Building val dataset...", flush=True)
                    total_val = int((meta.split_arr == "val").sum())
                    val_stride = max(1, total_val // args.max_val_windows)
                    val_ds = LOBDataset(meta, horizon, model_name,
                                        "val", T=args.T, stride=val_stride,
                                        cache_all=args.cache_dataset)
                    n_train_windows = len(train_ds)
                    n_val_windows = len(val_ds)
                    print(f"  Val windows:   {len(val_ds):,}", flush=True)

                    train_sampler = RGGroupedSampler(train_ds._index, shuffle=True)
                    train_loader = DataLoader(
                        train_ds, batch_size=args.batch_size, sampler=train_sampler,
                        num_workers=_nw, pin_memory=use_amp,
                        persistent_workers=(_nw > 0), drop_last=True,
                        prefetch_factor=(4 if _nw > 0 else None),
                    )
                    val_sampler = RGGroupedSampler(val_ds._index, shuffle=False)
                    val_loader = DataLoader(
                        val_ds, batch_size=args.batch_size, sampler=val_sampler,
                        num_workers=_nw, pin_memory=use_amp,
                        persistent_workers=(_nw > 0),
                        prefetch_factor=(4 if _nw > 0 else None),
                    )

                    # ── Train ────────────────────────────────────────────
                    model = DeepModel(model_name).to(device)
                    if args.compile:
                        model = torch.compile(model, mode="reduce-overhead")
                    train_stats = train_one_model(
                        model, train_loader, val_loader, ckpt_path,
                        epochs=args.epochs, patience=args.patience,
                        device=device, symbol=symbol, horizon=horizon,
                    )
                    print(
                        f"  Best val_loss={train_stats.best_val_loss:.4f}  ckpt={ckpt_path}",
                        flush=True,
                    )

                    if not ckpt_path.exists():
                        print(f"  WARNING: no checkpoint saved (val_loss was always NaN), "
                              f"skipping test eval for {symbol} h={horizon}.", flush=True)
                        continue

                    # Free training resources before test evaluation.
                    # persistent_workers keep forked processes (and their
                    # cached row groups) alive until the DataLoader is deleted.
                    del train_loader, val_loader, train_ds, val_ds
                    import gc; gc.collect()

                    if train_stats is not None:
                        _write_training_history_csv(
                            args.output_dir, model_name, symbol, horizon, train_stats
                        )

                else:
                    print(f"  Checkpoint found — skipping to evaluation.", flush=True)

                # ── Evaluate on test set ─────────────────────────────────
                model = DeepModel(model_name).to(device)
                model.load_state_dict(
                    torch.load(str(ckpt_path), map_location=device, weights_only=True)
                )
                model.eval()

                print("  Building test dataset...", flush=True)
                test_ds = LOBDataset(meta, horizon, model_name,
                                     "test", T=args.T, stride=1,
                                     cache_all=False)
                print(f"  Test windows:  {len(test_ds):,}", flush=True)

                if train_stats is not None and ckpt_path.exists():
                    _write_run_metadata_json(
                        args.output_dir,
                        model_name,
                        symbol,
                        horizon,
                        train_stats,
                        model,
                        batch_size=args.batch_size,
                        lr=0.01,
                        eps=1.0,
                        T=args.T,
                        stride_train=stride,
                        stride_val=val_stride,
                        max_train_windows=args.max_train_windows,
                        max_val_windows=args.max_val_windows,
                        n_train_windows=n_train_windows,
                        n_val_windows=n_val_windows,
                        n_test_windows=len(test_ds),
                        seed=SEED,
                        device=device,
                        patience=args.patience,
                        epochs_max=args.epochs,
                    )

                evaluate_model(
                    model, test_ds, args.batch_size, device,
                    symbol, horizon, model_name, args.output_dir,
                )


if __name__ == "__main__":
    main()
