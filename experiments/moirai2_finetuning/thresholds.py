"""Per-horizon γ_z threshold calibration on mid_z signal increments.

Vendored verbatim from ``scripts/tsfm/finetune_chronos2.py:284-328`` so this
experiment is fully self-contained (no cross-script imports). Keep in sync
with the canonical implementation if it changes — the comparison between
Chronos-2 LoRA and Moirai-2 LoRA is only meaningful when both use the same
γ_z calibration.
"""

from __future__ import annotations

import numpy as np


HORIZONS: list[int] = [10, 20, 50, 100, 1000]
SMOOTH_K: int = 5
MAX_HORIZON: int = max(HORIZONS)


def calibrate_mid_z_thresholds(
    mid_z: np.ndarray,
    split_arr: np.ndarray,
    date_arr: np.ndarray,
    horizons: list[int] = HORIZONS,
    k: int = SMOOTH_K,
    subsample: int = 100,
) -> dict[int, float]:
    """Per-horizon γ_h from training-split mid_z signal increments.

    Mirrors ``calibrate_signal_thresholds`` in ``scripts/tsfm/run_tsfm.py``
    for the ``mid_z`` signal type — γ_h = (|q33| + q67) / 2 of
    ``(smooth_h − mid_z[t])`` on the training split, computed per day to
    avoid crossing day boundaries.
    """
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
