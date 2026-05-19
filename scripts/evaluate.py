#!/usr/bin/env python3
"""
evaluate.py — Unified evaluation pipeline for all model predictions.

Reads predictions.parquet files from deep, TSFM, and AR model outputs,
computes classification metrics, Model Confidence Set (MCS), Diebold-Mariano
pairwise tests, and TSFM-specific forecasting metrics.

Output structure under results/evaluation/:
  classification_metrics.csv   — per (model, signal, symbol, horizon) accuracy, F1, kappa, MCC, bootstrap CIs, etc.
  confusion_matrices.json      — confusion matrices per experiment
  mcs_results.csv              — MCS membership per horizon
  dm_pairwise.csv              — Diebold-Mariano test results
  forecasting_metrics.csv      — TSFM-only MAE, RMSE, directional accuracy
  class_priors.csv             — test-set class proportions per run
  probabilistic_metrics.csv    — ROC-AUC, PR-AUC, Brier, ECE (where probas exist)
  reliability_bins.parquet     — binned confidence vs accuracy for reliability plots
  classification_reports/      — sklearn classification_report text per run
  training_history.csv         — aggregated training_history_h*.csv from deep runs
  run_metadata.csv             — aggregated run_metadata_h*.json from deep runs

Usage:
  python scripts/evaluate.py \\
    --results-dir results \\
    --output-dir  results/evaluation

  Deep models only (deeplob / deepof / deepvol), separate output folder:
    python scripts/evaluate.py \\
      --results-dir results \\
      --output-dir  results/evaluation_deep \\
      --only-model-family deep

  Skip expensive day-block bootstrap (faster):
    python scripts/evaluate.py --skip-bootstrap
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements_eval.txt
    _tqdm = None

_PROGRESS_ENABLED = True


def _progress(iterable, desc: str, total: int | None = None):
    """Wrap an iterable with a tqdm progress bar when enabled and available."""
    if not _PROGRESS_ENABLED or _tqdm is None:
        return iterable
    return _tqdm(iterable, desc=desc, total=total, leave=False, dynamic_ncols=True)


# ── Checkpoint / resume helpers ─────────────────────────────────────────────

_CHECKPOINT_DIR_NAME = ".checkpoints"
_BOOTSTRAP_CKPT_NAME = "bootstrap_cis.parquet"
_CI_COLS = ("accuracy_ci_lo", "accuracy_ci_hi", "f1_macro_ci_lo", "f1_macro_ci_hi")


def _entry_source_paths(entry: dict) -> list[Path]:
    """Return all source parquet paths for an entry (handles single or per-horizon layouts)."""
    p = entry["path"]
    if isinstance(p, list):
        return [Path(x) for x in p]
    return [Path(p)]


def _source_signature(entries: list[dict]) -> str:
    """SHA-256 over sorted (path, mtime_ns, size) — invalidates checkpoints when sources change."""
    items: list[tuple[str, int, int]] = []
    for e in entries:
        for p in _entry_source_paths(e):
            try:
                st = p.stat()
                items.append((str(p.resolve()), int(st.st_mtime_ns), int(st.st_size)))
            except FileNotFoundError:
                items.append((str(p), 0, 0))
    items.sort()
    h = hashlib.sha256()
    for path_str, mtime, size in items:
        h.update(f"{path_str}|{mtime}|{size}\n".encode())
    return h.hexdigest()


def _bootstrap_row_key(row) -> tuple:
    """Identity tuple for a classification_metrics row — used as checkpoint key."""
    ctx = row.get("context_len") if hasattr(row, "get") else row["context_len"]
    if pd.isna(ctx):
        ctx = None
    elif ctx is not None:
        try:
            ctx = int(ctx)
        except (TypeError, ValueError):
            pass
    return (str(row["model"]), str(row["signal"]), str(row["symbol"]), ctx, int(row["horizon"]))


def _save_bootstrap_checkpoint(path: Path, df: pd.DataFrame, signature: str) -> None:
    """Atomic write: parquet with source_signature embedded in schema metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[b"source_signature"] = signature.encode()
    existing_meta[b"checkpoint_kind"] = b"bootstrap_cis"
    existing_meta[b"checkpoint_timestamp"] = str(time.time()).encode()
    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, str(tmp), compression="snappy")
    os.replace(tmp, path)


def _load_bootstrap_checkpoint(path: Path, signature: str) -> pd.DataFrame | None:
    """Load checkpoint if source_signature matches; otherwise None."""
    if not path.exists():
        return None
    try:
        table = pq.read_table(str(path))
    except Exception as exc:
        print(f"  WARNING: could not read bootstrap checkpoint {path}: {exc}", flush=True)
        return None
    meta = table.schema.metadata or {}
    stored = meta.get(b"source_signature")
    if stored is None or stored.decode() != signature:
        print(
            "  Bootstrap checkpoint signature mismatch — source predictions have changed, "
            "recomputing from scratch.",
            flush=True,
        )
        return None
    return table.to_pandas()

HORIZONS: list[int] = [10, 20, 50, 100, 1000]
LABELS = [0, 1, 2]
PROBA_COLS = ["pred_proba_0", "pred_proba_1", "pred_proba_2"]


def _entry_parquet_path(entry: dict) -> Path:
    p = entry["path"]
    if isinstance(p, list):
        return Path(p[0])
    return Path(p)


@lru_cache(maxsize=512)
def _read_run_metadata(path_str: str) -> dict:
    """Parse tsfm_run JSON from Parquet file metadata (run_tsfm / finetune_tsfm)."""
    try:
        file_meta = pq.read_metadata(path_str)
        raw = file_meta.metadata
        if not raw:
            return {}
        blob = raw.get(b"tsfm_run")
        if blob is None and hasattr(raw, "get"):
            blob = raw.get("tsfm_run")  # type: ignore[arg-type]
        if blob is None:
            return {}
        if isinstance(blob, bytes):
            return json.loads(blob.decode("utf-8"))
        return json.loads(str(blob))
    except Exception:
        return {}


def _enrich_entry_tsfm_provenance(entry: dict) -> None:
    """Add model_id, model_revision, git_commit, run_timestamp_utc from predictions parquet metadata."""
    meta = _read_run_metadata(str(_entry_parquet_path(entry).resolve()))
    entry["model_id"] = meta.get("model_id")
    entry["model_revision"] = meta.get("model_revision")
    entry["git_commit"] = meta.get("git_commit")
    entry["run_timestamp_utc"] = meta.get("run_timestamp_utc")


from collections import OrderedDict

# Columns any stage in this script ever reads. Reading only these can cut
# per-file memory by ~10× when the source parquets carry full feature dumps.
_USED_COLS: tuple[str, ...] = (
    "true_label", "pred_class", "horizon", "date",
    "pred_proba_0", "pred_proba_1", "pred_proba_2",
    "pred_mid_smooth", "actual_mid_smooth",
    "split",  # defensive — predictions parquets are test-only; see _read_parquet_pruned
)

# Bounded LRU cache so a 100-file run with 1 GB parquets doesn't OOM the box.
# Override with the EVAL_READ_CACHE_MAX env var; set to 1 to effectively disable.
_READ_CACHE_MAX = max(1, int(os.environ.get("EVAL_READ_CACHE_MAX", "8")))
_READ_CACHE: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
_READ_FAILED: set[str] = set()


def _entry_cache_key(entry: dict) -> str:
    p = entry["path"]
    if isinstance(p, list):
        return "|".join(str(x) for x in p)
    return str(p)


def _read_parquet_pruned(path: Path) -> pd.DataFrame:
    """Read only the columns we ever use. Falls back to full read on schema error.

    Defensive check: if a 'split' column is present, every row must be 'test'.
    Predictions parquets are test-only by upstream construction (run_tsfm.py
    skips non-test days; train_deep.py builds a test-only LOBDataset for
    inference). The assertion guards against future pipeline changes that
    would silently include train/val rows in headline metrics. Older
    parquets without the column pass through unchecked.
    """
    p_str = str(path)
    try:
        names = set(pq.read_schema(p_str).names)
        cols = [c for c in _USED_COLS if c in names]
        if not cols:
            df = pd.read_parquet(p_str)
        else:
            df = pd.read_parquet(p_str, columns=cols)
    except (pa.ArrowInvalid, ValueError):
        df = pd.read_parquet(p_str)
    if "split" in df.columns:
        bad_count = int((df["split"] != "test").sum())
        if bad_count:
            seen = sorted(df["split"].astype(str).unique().tolist())
            raise AssertionError(
                f"{path}: predictions parquet contains {bad_count} non-test rows "
                f"(splits seen: {seen}). Predictions must be test-only."
            )
    return df


def read_predictions(entry: dict) -> pd.DataFrame:
    """Read predictions for an entry. Bounded-LRU cache + column pruning.

    Returns an empty DataFrame and logs a one-line warning if the source
    parquet is missing/empty/corrupt so a single bad file does not crash
    the whole pipeline.
    """
    key = _entry_cache_key(entry)
    cached = _READ_CACHE.get(key)
    if cached is not None:
        _READ_CACHE.move_to_end(key)
        return cached
    if key in _READ_FAILED:
        return pd.DataFrame()

    path = entry["path"]
    try:
        if isinstance(path, list):
            parts = []
            for p in path:
                if Path(p).stat().st_size == 0:
                    raise OSError(f"empty parquet: {p}")
                parts.append(_read_parquet_pruned(Path(p)))
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        else:
            if Path(path).stat().st_size == 0:
                raise OSError(f"empty parquet: {path}")
            df = _read_parquet_pruned(Path(path))
    except (FileNotFoundError, OSError, ValueError, pa.ArrowInvalid) as exc:
        print(
            f"  WARNING: skipping entry "
            f"{entry.get('model')}/{entry.get('signal')}/{entry.get('symbol')} — "
            f"could not read predictions ({type(exc).__name__}: {exc})",
            flush=True,
        )
        _READ_FAILED.add(key)
        return pd.DataFrame()

    _READ_CACHE[key] = df
    while len(_READ_CACHE) > _READ_CACHE_MAX:
        _READ_CACHE.popitem(last=False)
    return df


# ── Section 1: Prediction discovery ──────────────────────────────────────────

def discover_predictions(results_dir: Path, tsfm_dir: Path | None = None) -> list[dict]:
    """Scan results directory for all predictions.parquet files.

    Returns list of dicts with keys: path, model_family, model, signal, symbol.
    tsfm_dir overrides the default {results_dir}/tsfm path (e.g. for tsfm_repr).
    """
    entries = []

    # Deep models: results/deep/{deeplob,deepof,deepvol}/{SYMBOL}/predictions_h{n}.parquet
    # train_deep.py writes per-horizon files only; some symbols also have a
    # merged predictions.parquet left over from an older convention. When both
    # exist, prefer per-horizon (it's what the current training pipeline emits
    # and is consistently newer than the legacy merged file).
    deep_dir = results_dir / "deep"
    if deep_dir.exists():
        for model_dir in sorted(deep_dir.iterdir()):
            if model_dir.name in ("checkpoints",) or not model_dir.is_dir():
                continue
            for sym_dir in sorted(model_dir.iterdir()):
                pq_single = sym_dir / "predictions.parquet"
                pq_per_h = sorted(sym_dir.glob("predictions_h*.parquet"))
                if pq_per_h:
                    path = pq_per_h  # list — read_predictions handles both
                    if pq_single.exists():
                        warnings.warn(
                            f"{sym_dir}: both predictions.parquet and predictions_h*.parquet "
                            "present — using per-horizon files (merged file is treated as stale).",
                            stacklevel=1,
                        )
                elif pq_single.exists():
                    path = pq_single
                else:
                    continue
                entries.append({
                    "path": path,
                    "model_family": "deep",
                    "model": model_dir.name,
                    "signal": "lob",
                    "symbol": sym_dir.name,
                    "context_len": None,
                })

    # TSFM models: results/tsfm/{zeroshot,finetuned}/{model}/{signal}/{SYMBOL}/predictions.parquet
    # Also support flat layout: results/tsfm/{model}/{signal}/{SYMBOL}/predictions.parquet
    tsfm_dir = tsfm_dir or results_dir / "tsfm"
    if tsfm_dir.exists():
        for regime_or_model in sorted(tsfm_dir.iterdir()):
            if not regime_or_model.is_dir():
                continue
            if regime_or_model.name in ("zeroshot", "finetuned"):
                regime = regime_or_model.name
                for model_dir in sorted(regime_or_model.iterdir()):
                    if not model_dir.is_dir():
                        continue
                    for sig_dir in sorted(model_dir.iterdir()):
                        if not sig_dir.is_dir():
                            continue
                        for sym_dir in sorted(sig_dir.iterdir()):
                            pq = sym_dir / "predictions.parquet"
                            if pq.exists():
                                entries.append({
                                    "path": pq,
                                    "model_family": "tsfm",
                                    "model": f"{model_dir.name}_{regime}",
                                    "signal": sig_dir.name,
                                    "symbol": sym_dir.name,
                                    "context_len": None,
                                })
            else:
                # Flat layout: results/tsfm/{model}/{signal}/{SYMBOL}/ctx{T}/predictions.parquet
                for sig_dir in sorted(regime_or_model.iterdir()):
                    if not sig_dir.is_dir():
                        continue
                    for sym_dir in sorted(sig_dir.iterdir()):
                        if not sym_dir.is_dir():
                            continue
                        for ctx_dir in sorted(sym_dir.iterdir()):
                            if not ctx_dir.is_dir() or not ctx_dir.name.startswith("ctx"):
                                continue
                            pq = ctx_dir / "predictions.parquet"
                            if pq.exists():
                                try:
                                    ctx_len = int(ctx_dir.name[3:])
                                except ValueError:
                                    ctx_len = None
                                entries.append({
                                    "path": pq,
                                    "model_family": "tsfm",
                                    "model": regime_or_model.name,
                                    "signal": sig_dir.name,
                                    "symbol": sym_dir.name,
                                    "context_len": ctx_len,
                                })

    # AR model: results/ar/{SYMBOL}/predictions.parquet
    ar_dir = results_dir / "ar"
    if ar_dir.exists():
        for sym_dir in sorted(ar_dir.iterdir()):
            pq = sym_dir / "predictions.parquet"
            if pq.exists():
                entries.append({
                    "path": pq,
                    "model_family": "ar",
                    "model": "ar10",
                    "signal": "mid",
                    "symbol": sym_dir.name,
                    "context_len": None,
                })

    # Legacy AR path: results/deep/ar/{SYMBOL}/predictions.parquet
    legacy_ar = results_dir / "deep" / "ar"
    if legacy_ar.exists():
        for sym_dir in sorted(legacy_ar.iterdir()):
            pq = sym_dir / "predictions.parquet"
            if pq.exists():
                entries.append({
                    "path": pq,
                    "model_family": "ar",
                    "model": "ar10",
                    "signal": "mid",
                    "symbol": sym_dir.name,
                    "context_len": None,
                })

    # Logreg: results/logreg/{SYMBOL}/predictions.parquet
    logreg_dir = results_dir / "logreg"
    if logreg_dir.exists():
        for sym_dir in sorted(logreg_dir.iterdir()):
            pq = sym_dir / "predictions.parquet"
            if pq.exists():
                entries.append({
                    "path": pq,
                    "model_family": "logreg",
                    "model": "logreg",
                    "signal": "lob",
                    "symbol": sym_dir.name,
                    "context_len": None,
                })

    for entry in _progress(entries, desc="Reading provenance metadata", total=len(entries)):
        _enrich_entry_tsfm_provenance(entry)
    return entries


# ── Section 2: Classification metrics ────────────────────────────────────────

def _slice_valid_labels(hdf: pd.DataFrame) -> pd.DataFrame | None:
    """Return rows with true_label in {0,1,2}, or None if empty."""
    if hdf.empty:
        return None
    valid = hdf["true_label"].values != -1
    hdf = hdf.loc[valid]
    if hdf.empty:
        return None
    return hdf


def compute_classification_metrics(entries: list[dict]) -> pd.DataFrame:
    """Compute per-(model, signal, symbol, horizon) classification metrics."""
    rows = []
    for entry in _progress(entries, desc="Classification metrics", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue

            y_true = hdf["true_label"].values.astype(np.int64)
            y_pred = hdf["pred_class"].values.astype(np.int64)
            n = len(y_true)
            if n == 0:
                continue

            counts = np.bincount(y_true, minlength=3).astype(np.float64)
            priors = counts / max(n, 1)
            majority_baseline_acc = float(priors.max())

            prec = precision_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
            rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

            rows.append({
                "model": entry["model"],
                "model_family": entry["model_family"],
                "signal": entry["signal"],
                "symbol": entry["symbol"],
                "context_len": entry.get("context_len"),
                "model_id": entry.get("model_id"),
                "model_revision": entry.get("model_revision"),
                "git_commit": entry.get("git_commit"),
                "run_timestamp_utc": entry.get("run_timestamp_utc"),
                "horizon": h,
                "n_samples": n,
                "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                "f1_down": f1_score(y_true, y_pred, labels=[0], average="macro", zero_division=0),
                "f1_stationary": f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0),
                "f1_up": f1_score(y_true, y_pred, labels=[2], average="macro", zero_division=0),
                "precision_down": float(prec[0]),
                "precision_stationary": float(prec[1]),
                "precision_up": float(prec[2]),
                "recall_down": float(rec[0]),
                "recall_stationary": float(rec[1]),
                "recall_up": float(rec[2]),
                "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=LABELS)),
                "mcc": float(matthews_corrcoef(y_true, y_pred)),
                "majority_baseline_acc": majority_baseline_acc,
            })

    return pd.DataFrame(rows)


def compute_class_priors(entries: list[dict]) -> pd.DataFrame:
    """Per-(model, signal, symbol, horizon) empirical class priors on the test slice."""
    rows = []
    for entry in _progress(entries, desc="Class priors", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue
            y_true = hdf["true_label"].values.astype(np.int64)
            n = len(y_true)
            if n == 0:
                continue
            counts = np.bincount(y_true, minlength=3).astype(np.float64)
            pri = counts / n
            rows.append({
                "model": entry["model"],
                "model_family": entry["model_family"],
                "signal": entry["signal"],
                "symbol": entry["symbol"],
                "context_len": entry.get("context_len"),
                "model_id": entry.get("model_id"),
                "model_revision": entry.get("model_revision"),
                "git_commit": entry.get("git_commit"),
                "run_timestamp_utc": entry.get("run_timestamp_utc"),
                "horizon": h,
                "n_samples": n,
                "prior_down": float(pri[0]),
                "prior_stationary": float(pri[1]),
                "prior_up": float(pri[2]),
            })
    return pd.DataFrame(rows)


def export_classification_reports(entries: list[dict], reports_dir: Path) -> int:
    """Write sklearn classification_report text files per (entry, horizon)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    safe = lambda s: re.sub(r"[^\w\-.]+", "_", str(s))
    for entry in _progress(entries, desc="Classification reports", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue
            y_true = hdf["true_label"].values.astype(np.int64)
            y_pred = hdf["pred_class"].values.astype(np.int64)
            if len(y_true) == 0:
                continue
            report = classification_report(
                y_true, y_pred, labels=LABELS,
                target_names=["down", "stationary", "up"],
                zero_division=0,
            )
            fname = (
                f"{safe(entry['model'])}_{safe(entry['signal'])}_"
                f"{safe(entry['symbol'])}_h{h}.txt"
            )
            path = reports_dir / fname
            header = (
                f"model={entry['model']} signal={entry['signal']} "
                f"symbol={entry['symbol']} horizon={h}\n\n"
            )
            path.write_text(header + report, encoding="utf-8")
            n_written += 1
    return n_written


def compute_confusion_matrices(entries: list[dict]) -> dict:
    """Compute confusion matrices for all experiments."""
    result = {}
    for entry in _progress(entries, desc="Confusion matrices", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue
            y_true = hdf["true_label"].values.astype(np.int64)
            y_pred = hdf["pred_class"].values.astype(np.int64)

            cm = confusion_matrix(y_true, y_pred, labels=LABELS)
            key = f"{entry['model']}_{entry['signal']}_{entry['symbol']}_h{h}"
            result[key] = cm.tolist()

    return result


# ── Probabilistic metrics & reliability ─────────────────────────────────────

def label_binarize_ovr(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """One-hot for OvR metrics (avoid sklearn.utils dependency in older installs)."""
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def _multiclass_brier(y_true: np.ndarray, proba: np.ndarray, n_classes: int = 3) -> float:
    n = len(y_true)
    oh = np.zeros((n, n_classes), dtype=np.float64)
    oh[np.arange(n), y_true.astype(int)] = 1.0
    return float(np.mean(np.sum((oh - proba) ** 2, axis=1)))


def _confidence_bin_indices(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """Map max prob to [0 .. n_bins-1] with equal-width bins on [0, 1]."""
    idx = np.floor(conf.astype(np.float64) * n_bins).astype(np.int64)
    return np.clip(idx, 0, n_bins - 1)


def _multiclass_ece(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected calibration error using top-1 confidence (common multiclass simplification)."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bin_ids = _confidence_bin_indices(conf, n_bins)
    ece = 0.0
    n = len(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        m = bin_ids == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        acc_bin = float(correct[m].mean())
        conf_bin = float(conf[m].mean())
        ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def _reliability_bin_rows(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int,
) -> list[dict]:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bin_ids = _confidence_bin_indices(conf, n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = bin_ids == i
        cnt = int(m.sum())
        if cnt == 0:
            out.append({
                "bin_idx": i,
                "bin_lo": lo,
                "bin_hi": hi,
                "n_samples": 0,
                "avg_confidence": float("nan"),
                "accuracy": float("nan"),
            })
        else:
            out.append({
                "bin_idx": i,
                "bin_lo": lo,
                "bin_hi": hi,
                "n_samples": cnt,
                "avg_confidence": float(conf[m].mean()),
                "accuracy": float(correct[m].mean()),
            })
    return out


def compute_probabilistic_metrics(entries: list[dict]) -> pd.DataFrame:
    """ROC-AUC (OvR), PR-AUC (OvR), multiclass Brier, ECE — requires pred_proba_* columns."""
    rows = []
    for entry in _progress(entries, desc="Probabilistic metrics", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        if not all(c in df.columns for c in PROBA_COLS):
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue
            y_true = hdf["true_label"].values.astype(np.int64)
            proba = hdf[PROBA_COLS].values.astype(np.float64)
            if len(y_true) < 3:
                continue
            # Drop rows with invalid probas
            if not np.isfinite(proba).all():
                ok = np.isfinite(proba).all(axis=1)
                y_true = y_true[ok]
                proba = proba[ok]
            if len(y_true) == 0:
                continue

            row: dict = {
                "model": entry["model"],
                "model_family": entry["model_family"],
                "signal": entry["signal"],
                "symbol": entry["symbol"],
                "context_len": entry.get("context_len"),
                "model_id": entry.get("model_id"),
                "model_revision": entry.get("model_revision"),
                "git_commit": entry.get("git_commit"),
                "run_timestamp_utc": entry.get("run_timestamp_utc"),
                "horizon": h,
                "n_samples": len(y_true),
            }
            try:
                row["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=LABELS)
                )
            except ValueError:
                row["roc_auc_ovr_macro"] = float("nan")
            try:
                row["roc_auc_ovr_weighted"] = float(
                    roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=LABELS)
                )
            except ValueError:
                row["roc_auc_ovr_weighted"] = float("nan")
            try:
                y_bin = label_binarize_ovr(y_true, n_classes=3)
                pr_vals = []
                for k in range(3):
                    try:
                        pr_vals.append(average_precision_score(y_bin[:, k], proba[:, k]))
                    except ValueError:
                        pr_vals.append(float("nan"))
                row["pr_auc_ovr_macro"] = float(np.nanmean(pr_vals))
            except Exception:
                row["pr_auc_ovr_macro"] = float("nan")

            row["brier_multiclass"] = _multiclass_brier(y_true, proba)
            row["ece_10bins"] = _multiclass_ece(y_true, proba, n_bins=10)
            rows.append(row)

    return pd.DataFrame(rows)


def compute_reliability_bins(entries: list[dict], n_bins: int = 10) -> pd.DataFrame:
    """Long-form reliability table for plotting."""
    rows = []
    for entry in _progress(entries, desc="Reliability bins", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        if not all(c in df.columns for c in PROBA_COLS):
            continue
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            hdf = _slice_valid_labels(hdf)
            if hdf is None:
                continue
            y_true = hdf["true_label"].values.astype(np.int64)
            proba = hdf[PROBA_COLS].values.astype(np.float64)
            if len(y_true) == 0:
                continue
            if not np.isfinite(proba).all():
                ok = np.isfinite(proba).all(axis=1)
                y_true = y_true[ok]
                proba = proba[ok]
            if len(y_true) == 0:
                continue
            for br in _reliability_bin_rows(y_true, proba, n_bins=n_bins):
                rows.append({
                    "model": entry["model"],
                    "model_family": entry["model_family"],
                    "signal": entry["signal"],
                    "symbol": entry["symbol"],
                    "context_len": entry.get("context_len"),
                    "model_id": entry.get("model_id"),
                    "model_revision": entry.get("model_revision"),
                    "git_commit": entry.get("git_commit"),
                    "run_timestamp_utc": entry.get("run_timestamp_utc"),
                    "horizon": h,
                    **br,
                })
    return pd.DataFrame(rows)


# ── Bootstrap CIs (day block) ─────────────────────────────────────────────────

def _bootstrap_metrics_day_block(
    hdf: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float, float] | None:
    """Return (acc_lo, acc_hi, f1_lo, f1_hi) or None if not applicable.

    Vectorised day-block bootstrap. Per-day aggregates (counts, correct, and
    per-class TP/FP/FN) are precomputed once, then `n_bootstrap` resamples are
    drawn jointly as an integer index matrix and reduced in a single pass.
    Equivalent to the previous loop with sklearn accuracy_score / f1_score
    (average='macro', zero_division=0).
    """
    if "date" not in hdf.columns:
        return None
    hdf = _slice_valid_labels(hdf)
    if hdf is None or hdf.empty:
        return None
    y_true = hdf["true_label"].values.astype(np.int64)
    y_pred = hdf["pred_class"].values.astype(np.int64)
    dates = hdf["date"].astype(str).values
    unique_days, inv = np.unique(dates, return_inverse=True)
    D = len(unique_days)
    if D < 1:
        return None

    # Per-day aggregates (length D)
    correct = (y_true == y_pred).astype(np.int64)
    n_d = np.bincount(inv, minlength=D).astype(np.int64)
    correct_d = np.bincount(inv, weights=correct, minlength=D).astype(np.int64)

    n_classes = 3
    tp_d = np.zeros((n_classes, D), dtype=np.int64)
    fp_d = np.zeros((n_classes, D), dtype=np.int64)
    fn_d = np.zeros((n_classes, D), dtype=np.int64)
    for c in range(n_classes):
        true_c = (y_true == c)
        pred_c = (y_pred == c)
        tp_d[c] = np.bincount(inv, weights=(true_c & pred_c).astype(np.int64), minlength=D)
        fp_d[c] = np.bincount(inv, weights=(~true_c & pred_c).astype(np.int64), minlength=D)
        fn_d[c] = np.bincount(inv, weights=(true_c & ~pred_c).astype(np.int64), minlength=D)

    # Vectorised resampling: (B, D) integer index matrix
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, D, size=(n_bootstrap, D))   # (B, D)

    n_b = n_d[sampled].sum(axis=1)                         # (B,)
    correct_b = correct_d[sampled].sum(axis=1)             # (B,)
    valid = n_b > 0
    if not valid.any():
        return None

    accs = np.where(valid, correct_b / np.maximum(n_b, 1), np.nan)

    tp_b = tp_d[:, sampled].sum(axis=2)                    # (C, B)
    fp_b = fp_d[:, sampled].sum(axis=2)                    # (C, B)
    fn_b = fn_d[:, sampled].sum(axis=2)                    # (C, B)
    denom = 2 * tp_b + fp_b + fn_b                         # (C, B)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_per_class = np.where(denom > 0, 2 * tp_b / denom, 0.0)
    f1s = f1_per_class.mean(axis=0)                        # (B,)
    f1s = np.where(valid, f1s, np.nan)

    return (
        float(np.nanpercentile(accs, 2.5)),
        float(np.nanpercentile(accs, 97.5)),
        float(np.nanpercentile(f1s, 2.5)),
        float(np.nanpercentile(f1s, 97.5)),
    )


def add_bootstrap_cis(
    cls_df: pd.DataFrame,
    entries: list[dict],
    n_bootstrap: int,
    seed: int,
    checkpoint_path: Path | None = None,
    checkpoint_interval: float = 300.0,
    source_signature: str | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Add accuracy_ci_lo/hi and f1_macro_ci_lo/hi to classification_metrics.

    If ``checkpoint_path`` is provided, partial results are flushed every
    ``checkpoint_interval`` seconds so a crash mid-run can resume on the next
    invocation. The checkpoint is invalidated if ``source_signature`` no longer
    matches the one embedded in the file.
    """
    if cls_df.empty:
        return cls_df

    out = cls_df.copy()
    for col in _CI_COLS:
        if col not in out.columns:
            out[col] = float("nan")

    # ── Try to resume ────────────────────────────────────────────────────
    done_keys: set[tuple] = set()
    if resume and checkpoint_path is not None and source_signature is not None:
        ckpt = _load_bootstrap_checkpoint(checkpoint_path, source_signature)
        if ckpt is not None and all(c in ckpt.columns for c in _CI_COLS):
            ckpt_map: dict[tuple, tuple[float, float, float, float]] = {}
            for _, r in ckpt.iterrows():
                vals = tuple(r[c] for c in _CI_COLS)
                if not any(pd.isna(v) for v in vals):
                    ckpt_map[_bootstrap_row_key(r)] = tuple(float(v) for v in vals)
            for i, r in out.iterrows():
                k = _bootstrap_row_key(r)
                if k in ckpt_map:
                    a0, a1, f0, f1 = ckpt_map[k]
                    out.at[i, "accuracy_ci_lo"] = a0
                    out.at[i, "accuracy_ci_hi"] = a1
                    out.at[i, "f1_macro_ci_lo"] = f0
                    out.at[i, "f1_macro_ci_hi"] = f1
                    done_keys.add(k)
            if done_keys:
                print(
                    f"  Resumed bootstrap from checkpoint: "
                    f"{len(done_keys)}/{len(out)} rows already done.",
                    flush=True,
                )

    last_flush = time.monotonic()
    n_completed_session = 0

    # Index entries by (model, signal, symbol, context_len) for O(1) lookup
    # and group rows so each prediction file is read once across all horizons.
    def _entry_key(model, signal, symbol, ctx):
        return (model, signal, symbol, None if ctx is None or pd.isna(ctx) else ctx)

    entry_lookup: dict[tuple, dict] = {}
    for e in entries:
        entry_lookup[_entry_key(e["model"], e["signal"], e["symbol"], e.get("context_len"))] = e

    # Sort iteration order by entry key so each prediction parquet is loaded
    # once and reused for every horizon row of that entry.
    order = sorted(
        out.index,
        key=lambda i: (
            str(out.at[i, "model"]),
            str(out.at[i, "signal"]),
            str(out.at[i, "symbol"]),
            "" if pd.isna(out.at[i, "context_len"]) else str(out.at[i, "context_len"]),
        ),
    )

    iterator = ((i, out.loc[i]) for i in order)
    if _PROGRESS_ENABLED and _tqdm is not None:
        iterator = _tqdm(
            iterator,
            desc=f"Bootstrap CIs (n={n_bootstrap})",
            total=len(out),
            leave=False,
            dynamic_ncols=True,
            initial=len(done_keys),
        )

    cached_entry_key: tuple | None = None
    cached_df: pd.DataFrame | None = None

    for i, row in iterator:
        key = _bootstrap_row_key(row)
        if key in done_keys:
            continue

        row_ctx = row.get("context_len")
        if pd.isna(row_ctx):
            row_ctx = None
        ekey = _entry_key(row["model"], row["signal"], row["symbol"], row_ctx)
        entry = entry_lookup.get(ekey)

        if entry is None:
            a0 = a1 = f0 = f1 = float("nan")
        else:
            if cached_entry_key != ekey:
                cached_df = read_predictions(entry)
                cached_entry_key = ekey
            df = cached_df
            if df.empty or "horizon" not in df.columns:
                ci = None
            else:
                hdf = df[df["horizon"] == int(row["horizon"])]
                ci = _bootstrap_metrics_day_block(hdf, n_bootstrap=n_bootstrap, seed=seed)
            if ci is None:
                a0 = a1 = f0 = f1 = float("nan")
            else:
                a0, a1, f0, f1 = ci

        out.at[i, "accuracy_ci_lo"] = a0
        out.at[i, "accuracy_ci_hi"] = a1
        out.at[i, "f1_macro_ci_lo"] = f0
        out.at[i, "f1_macro_ci_hi"] = f1
        done_keys.add(key)
        n_completed_session += 1

        if (
            checkpoint_path is not None
            and source_signature is not None
            and checkpoint_interval > 0
        ):
            now = time.monotonic()
            if now - last_flush >= checkpoint_interval:
                _save_bootstrap_checkpoint(checkpoint_path, out, source_signature)
                last_flush = now

    # Final flush after a productive session
    if (
        checkpoint_path is not None
        and source_signature is not None
        and n_completed_session > 0
    ):
        _save_bootstrap_checkpoint(checkpoint_path, out, source_signature)

    return out


# ── Aggregate deep training logs ──────────────────────────────────────────────

def aggregate_training_logs(results_dir: Path, output_dir: Path) -> None:
    """Concatenate results/deep/*/*/training_history_h*.csv and run_metadata_h*.json."""
    deep_dir = results_dir / "deep"
    hist_frames: list[pd.DataFrame] = []
    meta_rows: list[dict] = []

    if not deep_dir.exists():
        warnings.warn(
            "No results/deep directory — wrote empty training_history.csv and run_metadata.csv.",
            stacklevel=1,
        )
        pd.DataFrame().to_csv(output_dir / "training_history.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "run_metadata.csv", index=False)
        return

    for model_dir in sorted(deep_dir.iterdir()):
        if model_dir.name in ("checkpoints",) or not model_dir.is_dir():
            continue
        for sym_dir in sorted(model_dir.iterdir()):
            if not sym_dir.is_dir():
                continue
            for p in sorted(sym_dir.glob("training_history_h*.csv")):
                m = re.search(r"training_history_h(\d+)\.csv$", p.name)
                if not m:
                    continue
                h = int(m.group(1))
                try:
                    sub = pd.read_csv(p)
                except Exception as e:
                    print(f"  WARNING: could not read {p}: {e}", flush=True)
                    continue
                sub["model"] = model_dir.name
                sub["symbol"] = sym_dir.name
                sub["horizon"] = h
                hist_frames.append(sub)
            for p in sorted(sym_dir.glob("run_metadata_h*.json")):
                try:
                    with open(p, encoding="utf-8") as f:
                        meta = json.load(f)
                    meta_rows.append(meta)
                except Exception as e:
                    print(f"  WARNING: could not read {p}: {e}", flush=True)

    hist_path = output_dir / "training_history.csv"
    meta_path = output_dir / "run_metadata.csv"

    if hist_frames:
        pd.concat(hist_frames, ignore_index=True).to_csv(hist_path, index=False)
        print(f"  Saved training history → {hist_path} ({len(hist_frames)} files merged)", flush=True)
    else:
        pd.DataFrame().to_csv(hist_path, index=False)
        print(
            "  No training_history_h*.csv found under results/deep/ "
            "(expected for runs trained before logging was added). "
            f"Wrote empty {hist_path}",
            flush=True,
        )

    if meta_rows:
        pd.DataFrame(meta_rows).to_csv(meta_path, index=False)
        print(f"  Saved run metadata → {meta_path} ({len(meta_rows)} files merged)", flush=True)
    else:
        pd.DataFrame().to_csv(meta_path, index=False)
        print(
            "  No run_metadata_h*.json found under results/deep/. "
            f"Wrote empty {meta_path}",
            flush=True,
        )


# ── Section 3: TSFM Forecasting metrics ─────────────────────────────────────

def compute_forecasting_metrics(entries: list[dict]) -> pd.DataFrame:
    """Compute MAE, RMSE, directional accuracy for TSFM predictions.

    Requires pred_mid_smooth and actual_mid_smooth columns in the Parquet.
    """
    rows = []
    for entry in _progress(entries, desc="Forecasting metrics", total=len(entries)):
        if entry["model_family"] != "tsfm":
            continue
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        if "pred_mid_smooth" not in df.columns or "actual_mid_smooth" not in df.columns:
            continue

        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            if hdf.empty:
                continue

            pred = hdf["pred_mid_smooth"].values
            actual = hdf["actual_mid_smooth"].values
            valid = np.isfinite(pred) & np.isfinite(actual)
            pred, actual = pred[valid], actual[valid]
            if len(pred) == 0:
                continue

            errors = pred - actual
            mae = float(np.mean(np.abs(errors)))
            rmse = float(np.sqrt(np.mean(errors ** 2)))

            if len(pred) > 1:
                pred_dir = np.sign(np.diff(pred))
                actual_dir = np.sign(np.diff(actual))
                dir_acc = float(np.mean(pred_dir == actual_dir))
            else:
                dir_acc = float("nan")

            rows.append({
                "model": entry["model"],
                "signal": entry["signal"],
                "symbol": entry["symbol"],
                "context_len": entry.get("context_len"),
                "model_id": entry.get("model_id"),
                "model_revision": entry.get("model_revision"),
                "git_commit": entry.get("git_commit"),
                "run_timestamp_utc": entry.get("run_timestamp_utc"),
                "horizon": h,
                "n_samples": len(pred),
                "mae": mae,
                "rmse": rmse,
                "directional_accuracy": dir_acc,
            })

    return pd.DataFrame(rows)


# ── Section 4: Model Confidence Set (MCS) ───────────────────────────────────

def _candidate_id(entry: dict) -> str:
    """Build a unique candidate identifier for MCS / DM tables.

    Includes the (signal, context_len) so that ctx-sweep entries from the same
    base model are treated as distinct competitors instead of colliding on
    `model` alone (last-write-wins).
    """
    parts = [entry["model"], entry.get("signal", "")]
    ctx = entry.get("context_len")
    if ctx is not None:
        parts.append(f"ctx{int(ctx)}")
    return "__".join(p for p in parts if p)


IID_BENCHMARK_ID = "__iid_benchmark__"


def _iid_benchmark_loss(true_labels: np.ndarray, symbol: str, horizon: int,
                        n_classes: int = 3) -> np.ndarray:
    """0-1 loss vector for the unpredictive IID benchmark (Hansen et al. 2011).

    The benchmark assumes returns are IID under the empirical training class
    distribution. By γ-quantile (q33/q67) construction this distribution is
    approximately uniform over {down, stationary, up}, so we sample predictions
    uniformly. Seed is derived from (symbol, horizon) for reproducibility.
    """
    seed = abs(hash((symbol, int(horizon)))) % (2**32)
    rng = np.random.default_rng(seed)
    preds = rng.integers(0, n_classes, size=len(true_labels))
    return (preds != true_labels).astype(float)


def compute_mcs(entries: list[dict],
                alphas: tuple[float, ...] = (0.05, 0.01),
                include_iid_benchmark: bool = True) -> pd.DataFrame:
    """Compute Hansen's Model Confidence Set per (symbol, horizon).

    Each (model, signal, context_len) variant is treated as a distinct
    candidate so context-length sweeps and signal sweeps for the same base
    model compete within the same MCS instead of overwriting each other.

    If ``include_iid_benchmark`` is True (default), an unpredictive IID
    benchmark candidate is added to every (symbol, horizon) pool — its
    membership in the MCS indicates that no real model statistically beats
    "predict from the empirical training distribution", i.e. no predictability
    is detected on that cell (cf. Lucchese et al. 2024, Def. 4.1).

    Uses 0-1 loss (misclassification) as the loss function.

    ``alphas`` is the tuple of significance levels at which membership flags
    are emitted (one ``in_mcs_{alpha}`` column per level, e.g. ``in_mcs_05``).
    ``in_mcs`` (alias for the first alpha, conventionally 0.05) is kept for
    backward compatibility with existing notebooks.

    Falls back to a simple ranking if the arch package is unavailable.
    """
    try:
        from arch.bootstrap import MCS as ArchMCS
        has_arch = True
    except ImportError:
        has_arch = False
        print("WARNING: arch package not installed — MCS will use loss ranking only.")

    if not alphas:
        raise ValueError("compute_mcs: alphas tuple must contain at least one level")

    def _alpha_suffix(a: float) -> str:
        return f"{int(round(a * 100)):02d}"

    alpha_cols = [(a, f"in_mcs_{_alpha_suffix(a)}") for a in alphas]
    primary_col = alpha_cols[0][1]

    grouped: dict[tuple[str, int], dict[str, np.ndarray]] = defaultdict(dict)
    candidate_meta: dict[tuple[str, int, str], dict[str, object]] = {}
    iid_pool: dict[tuple[str, int], np.ndarray] = {}
    for entry in _progress(entries, desc="MCS: loading losses", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        cand_id = _candidate_id(entry)
        for h in HORIZONS:
            hdf = df[df["horizon"] == h].copy()
            if hdf.empty:
                continue
            valid = hdf["true_label"] != -1
            hdf = hdf[valid]
            if hdf.empty:
                continue
            true = hdf["true_label"].values
            loss = (true != hdf["pred_class"].values).astype(float)
            key = (entry["symbol"], h)
            grouped[key][cand_id] = loss
            candidate_meta[(entry["symbol"], h, cand_id)] = {
                "model": entry["model"],
                "signal": entry.get("signal"),
                "context_len": entry.get("context_len"),
                "model_id": entry.get("model_id"),
                "model_revision": entry.get("model_revision"),
                "git_commit": entry.get("git_commit"),
                "run_timestamp_utc": entry.get("run_timestamp_utc"),
            }
            if include_iid_benchmark and key not in iid_pool:
                iid_pool[key] = true

    if include_iid_benchmark:
        for (symbol, h), true in iid_pool.items():
            grouped[(symbol, h)][IID_BENCHMARK_ID] = _iid_benchmark_loss(true, symbol, h)
            candidate_meta[(symbol, h, IID_BENCHMARK_ID)] = {
                "model": "iid_benchmark",
                "signal": None,
                "context_len": None,
                "model_id": None,
                "model_revision": None,
                "git_commit": None,
                "run_timestamp_utc": None,
            }

    def _row(symbol: str, h: int, cand_id: str, loss_df: pd.DataFrame,
             pvalue: float) -> dict:
        meta = candidate_meta.get((symbol, h, cand_id), {})
        row = {
            "symbol": symbol,
            "horizon": h,
            "model": meta.get("model", cand_id),
            "signal": meta.get("signal"),
            "context_len": meta.get("context_len"),
            "candidate_id": cand_id,
            "model_id": meta.get("model_id"),
            "model_revision": meta.get("model_revision"),
            "git_commit": meta.get("git_commit"),
            "run_timestamp_utc": meta.get("run_timestamp_utc"),
            "pvalue": pvalue,
            "mean_loss": float(loss_df[cand_id].mean()),
        }
        for a, col in alpha_cols:
            row[col] = (pvalue >= a) if not np.isnan(pvalue) else True
        row["in_mcs"] = row[primary_col]
        return row

    def _dedup_loss_columns(
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, str]]:
        """Drop columns whose loss vector is bit-identical to a kept column.

        Returns ``(deduplicated_df, dup_to_rep)``. Two candidates with identical
        loss vectors break ``arch.bootstrap.MCS`` (loss-difference variance is 0,
        causing a divide-by-zero deep in the bootstrap). We keep the first
        (sorted) candidate of each duplicate group and map the rest to it so
        they inherit its p-value in the output.
        """
        seen: dict[bytes, str] = {}
        keep: list[str] = []
        dup_to_rep: dict[str, str] = {}
        for cand_id in sorted(df.columns):
            key = np.ascontiguousarray(df[cand_id].values).tobytes()
            rep = seen.get(key)
            if rep is None:
                seen[key] = cand_id
                keep.append(cand_id)
            else:
                dup_to_rep[cand_id] = rep
        return df[keep], dup_to_rep

    rows = []
    # Run MCS once at the smallest (most permissive) alpha; p-values are
    # alpha-independent, so we threshold them at each level for membership.
    mcs_size = min(alphas)
    grouped_items = sorted(grouped.items())
    for (symbol, h), cand_losses in _progress(
        grouped_items, desc="MCS: computing", total=len(grouped_items)
    ):
        if len(cand_losses) < 2:
            continue

        min_len = min(len(v) for v in cand_losses.values())
        loss_df = pd.DataFrame({
            name: arr[:min_len] for name, arr in cand_losses.items()
        })

        # Drop bit-identical loss vectors before MCS; preserve them in the
        # output by inheriting the kept candidate's p-value.
        mcs_df, dup_to_rep = _dedup_loss_columns(loss_df)
        for dup, rep in dup_to_rep.items():
            print(
                f"  MCS: dedup at {symbol}/h={h} — '{dup}' has loss identical "
                f"to '{rep}'; inheriting its p-value.",
                flush=True,
            )

        def _pv_for(cand_id: str, pvals_idx) -> float:
            source = dup_to_rep.get(cand_id, cand_id)
            if pvals_idx is None or source not in pvals_idx.index:
                return 0.0
            return float(pvals_idx.loc[source, "Pvalue"])

        if mcs_df.shape[1] < 2:
            # All candidates collapsed to one equivalence class — none can be
            # statistically separated, so they are all trivially in the MCS.
            for cand_id in loss_df.columns:
                rows.append(_row(symbol, h, cand_id, loss_df, pvalue=1.0))
            continue

        if has_arch:
            try:
                mcs = ArchMCS(mcs_df, size=mcs_size, seed=42)
                mcs.compute()
                pvals = mcs.pvalues
                for cand_id in loss_df.columns:
                    rows.append(_row(symbol, h, cand_id, loss_df, pvalue=_pv_for(cand_id, pvals)))
            except Exception as e:
                print(f"  MCS failed for {symbol}/h={h}: {e}")
                for cand_id in loss_df.columns:
                    rows.append(_row(symbol, h, cand_id, loss_df, pvalue=float("nan")))
        else:
            for cand_id in loss_df.columns:
                rows.append(_row(symbol, h, cand_id, loss_df, pvalue=float("nan")))

    return pd.DataFrame(rows)


# ── Section 5: Diebold-Mariano test ─────────────────────────────────────────

def diebold_mariano_test(
    loss1: np.ndarray, loss2: np.ndarray, h_ahead: int = 1,
) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test.

    Returns (DM statistic, p-value).
    H0: E[loss1 - loss2] = 0.
    """
    from scipy import stats

    d = loss1 - loss2
    n = len(d)
    if n < 2:
        return 0.0, 1.0

    mean_d = d.mean()
    gamma_0 = np.mean((d - mean_d) ** 2)
    gamma_sum = 0.0
    for k in range(1, h_ahead):
        gamma_k = np.mean((d[k:] - mean_d) * (d[:-k] - mean_d))
        gamma_sum += gamma_k
    var_d = (gamma_0 + 2 * gamma_sum) / n

    if var_d <= 0:
        return 0.0, 1.0

    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 2 * stats.t.sf(abs(dm_stat), df=n - 1)
    return float(dm_stat), float(p_value)


def compute_dm_pairwise(entries: list[dict]) -> pd.DataFrame:
    """Pairwise Diebold-Mariano tests between all candidates per (symbol, horizon).

    Candidates are keyed on (model, signal, context_len) — same convention as
    `compute_mcs` — so ctx variants of one base model show up as distinct
    competitors rather than overwriting each other.
    """
    grouped: dict[tuple[str, int], dict[str, np.ndarray]] = defaultdict(dict)
    candidate_meta: dict[str, dict[str, object]] = {}
    for entry in _progress(entries, desc="DM: loading losses", total=len(entries)):
        df = read_predictions(entry)
        if df.empty or "horizon" not in df.columns:
            continue
        cand_id = _candidate_id(entry)
        candidate_meta[cand_id] = {
            "model": entry["model"],
            "signal": entry.get("signal"),
            "context_len": entry.get("context_len"),
        }
        for h in HORIZONS:
            hdf = df[df["horizon"] == h]
            if hdf.empty:
                continue
            valid = hdf["true_label"] != -1
            hdf = hdf[valid]
            if hdf.empty:
                continue
            loss = (hdf["true_label"].values != hdf["pred_class"].values).astype(float)
            grouped[(entry["symbol"], h)][cand_id] = loss

    rows = []
    grouped_items = sorted(grouped.items())
    for (symbol, h), cand_losses in _progress(
        grouped_items, desc="DM: pairwise tests", total=len(grouped_items)
    ):
        cands = sorted(cand_losses.keys())
        for i, c1 in enumerate(cands):
            m1 = candidate_meta.get(c1, {})
            for c2 in cands[i + 1:]:
                m2 = candidate_meta.get(c2, {})
                min_len = min(len(cand_losses[c1]), len(cand_losses[c2]))
                l1 = cand_losses[c1][:min_len]
                l2 = cand_losses[c2][:min_len]
                dm_stat, pval = diebold_mariano_test(l1, l2)
                rows.append({
                    "symbol": symbol,
                    "horizon": h,
                    "candidate_1": c1,
                    "candidate_2": c2,
                    "model_1": m1.get("model", c1),
                    "model_2": m2.get("model", c2),
                    "signal_1": m1.get("signal"),
                    "signal_2": m2.get("signal"),
                    "context_len_1": m1.get("context_len"),
                    "context_len_2": m2.get("context_len"),
                    "dm_statistic": dm_stat,
                    "p_value": pval,
                    "significant_5pct": pval < 0.05,
                    "better_candidate": c1 if dm_stat < 0 else c2,
                })

    return pd.DataFrame(rows)


# ── Section 6: Entry point ───────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Root results directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"),
                        help="Output directory for evaluation results.")
    parser.add_argument("--tsfm-dir", type=Path, default=None,
                        help="Override TSFM results dir (default: {results-dir}/tsfm).")
    parser.add_argument(
        "--mcs-alpha",
        type=str,
        default="0.05,0.01",
        help=(
            "MCS significance level(s), comma-separated. Default: '0.05,0.01' "
            "(matches Lucchese et al. 2024). Membership flags are emitted as "
            "in_mcs_05 / in_mcs_01; in_mcs aliases the first level."
        ),
    )
    parser.add_argument(
        "--no-iid-benchmark",
        dest="include_iid_benchmark",
        action="store_false",
        help=(
            "Disable the unpredictive IID benchmark candidate in the MCS pool. "
            "By default the benchmark is included so per-cell predictability "
            "can be detected (cf. paper Def. 4.1)."
        ),
    )
    parser.set_defaults(include_iid_benchmark=True)
    parser.add_argument("--skip-bootstrap", action="store_true",
                        help="Skip day-block bootstrap CIs (faster on large result sets).")
    parser.add_argument("--bootstrap-n", type=int, default=1000,
                        dest="bootstrap_n",
                        help="Bootstrap resamples for accuracy / F1 CIs (default: 1000).")
    parser.add_argument("--bootstrap-seed", type=int, default=42,
                        dest="bootstrap_seed",
                        help="RNG seed for bootstrap (default: 42).")
    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=300.0,
        help=(
            "Seconds between mid-stage checkpoint flushes for the bootstrap "
            "stage (default: 300). Pass 0 to disable checkpointing."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for checkpoint files (default: {output-dir}/.checkpoints).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help=(
            "Do not resume from an existing bootstrap checkpoint; start fresh "
            "and overwrite the checkpoint on first flush."
        ),
    )
    parser.set_defaults(resume=True)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Skip a stage whose final output file already exists in --output-dir. "
            "Useful for resuming after a crash without re-running cheap stages."
        ),
    )
    parser.add_argument(
        "--no-progress",
        dest="show_progress",
        action="store_false",
        help="Disable tqdm progress bars (useful for non-TTY logs).",
    )
    parser.set_defaults(show_progress=True)
    parser.add_argument(
        "--only-model-family",
        type=str,
        default=None,
        choices=["deep", "tsfm", "ar", "logreg"],
        dest="only_model_family",
        help="Only evaluate entries from this family (e.g. deep → deeplob/deepof/deepvol).",
    )
    args = parser.parse_args()

    global _PROGRESS_ENABLED
    _PROGRESS_ENABLED = bool(args.show_progress) and _tqdm is not None
    if args.show_progress and _tqdm is None:
        print("  (tqdm not installed — progress bars disabled)", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Discovering prediction files...", flush=True)
    entries = discover_predictions(args.results_dir, tsfm_dir=args.tsfm_dir)
    if args.only_model_family:
        n_before = len(entries)
        entries = [e for e in entries if e["model_family"] == args.only_model_family]
        print(
            f"Filter --only-model-family={args.only_model_family!r}: "
            f"{len(entries)}/{n_before} entries",
            flush=True,
        )
    if not entries:
        print("No prediction files found (or none after filter). Run training/inference first.")
        aggregate_training_logs(args.results_dir, args.output_dir)
        return

    print(f"Found {len(entries)} prediction files:")
    for e in entries:
        print(f"  {e['model']:20s}  {e['signal']:5s}  {e['symbol']:6s}  {e['path']}")

    # Set up checkpoint dir + source signature
    checkpoint_dir = args.checkpoint_dir or (args.output_dir / _CHECKPOINT_DIR_NAME)
    source_signature = _source_signature(entries)
    bootstrap_ckpt_path = checkpoint_dir / _BOOTSTRAP_CKPT_NAME

    # Classification metrics
    print("\n=== Classification metrics ===", flush=True)
    cls_path = args.output_dir / "classification_metrics.csv"
    if args.skip_existing and cls_path.exists():
        print(f"  --skip-existing: loading {cls_path}", flush=True)
        cls_df = pd.read_csv(cls_path)
    else:
        cls_df = compute_classification_metrics(entries)
        if not cls_df.empty:
            if not args.skip_bootstrap:
                print(
                    f"  Computing day-block bootstrap CIs (n={args.bootstrap_n}); "
                    f"checkpoint every {args.checkpoint_interval:g}s → {bootstrap_ckpt_path}",
                    flush=True,
                )
                cls_df = add_bootstrap_cis(
                    cls_df, entries,
                    n_bootstrap=args.bootstrap_n,
                    seed=args.bootstrap_seed,
                    checkpoint_path=bootstrap_ckpt_path,
                    checkpoint_interval=args.checkpoint_interval,
                    source_signature=source_signature,
                    resume=args.resume,
                )
            else:
                print("  Skipping bootstrap CIs (--skip-bootstrap).", flush=True)

            cls_df.to_csv(cls_path, index=False)
            # Bootstrap finished cleanly — promote checkpoint by removing it
            if bootstrap_ckpt_path.exists():
                try:
                    bootstrap_ckpt_path.unlink()
                except OSError as exc:
                    print(f"  WARNING: could not remove bootstrap checkpoint: {exc}", flush=True)
            print(f"  Saved {len(cls_df)} rows → {cls_path}")
        else:
            print("  No classification results.")

    if not cls_df.empty:
        print("\nSummary (accuracy by model × horizon, averaged across symbols):")
        pivot = cls_df.pivot_table(
            values="accuracy", index="model", columns="horizon", aggfunc="mean"
        )
        print(pivot.round(4).to_string())

    # Class priors
    print("\n=== Class priors ===", flush=True)
    pri_path = args.output_dir / "class_priors.csv"
    if args.skip_existing and pri_path.exists():
        print(f"  --skip-existing: {pri_path} already present.", flush=True)
    else:
        pri_df = compute_class_priors(entries)
        if not pri_df.empty:
            pri_df.to_csv(pri_path, index=False)
            print(f"  Saved {len(pri_df)} rows → {pri_path}")
        else:
            print("  No class prior rows.")

    # Classification reports (text)
    print("\n=== Classification reports ===", flush=True)
    rep_dir = args.output_dir / "classification_reports"
    if args.skip_existing and rep_dir.exists() and any(rep_dir.iterdir()):
        print(f"  --skip-existing: {rep_dir}/ already populated.", flush=True)
    else:
        n_rep = export_classification_reports(entries, rep_dir)
        print(f"  Wrote {n_rep} report files → {rep_dir}/")

    # Probabilistic metrics
    print("\n=== Probabilistic metrics ===", flush=True)
    prob_path = args.output_dir / "probabilistic_metrics.csv"
    if args.skip_existing and prob_path.exists():
        print(f"  --skip-existing: {prob_path} already present.", flush=True)
    else:
        prob_df = compute_probabilistic_metrics(entries)
        if not prob_df.empty:
            prob_df.to_csv(prob_path, index=False)
            print(f"  Saved {len(prob_df)} rows → {prob_path}")
        else:
            print("  No rows (need pred_proba_0/1/2 columns).")

    # Reliability bins
    print("\n=== Reliability bins ===", flush=True)
    rel_path = args.output_dir / "reliability_bins.parquet"
    if args.skip_existing and rel_path.exists():
        print(f"  --skip-existing: {rel_path} already present.", flush=True)
    else:
        rel_df = compute_reliability_bins(entries, n_bins=10)
        if not rel_df.empty:
            pq.write_table(pa.Table.from_pandas(rel_df, preserve_index=False), str(rel_path), compression="snappy")
            print(f"  Saved {len(rel_df)} rows → {rel_path}")
        else:
            print("  No reliability rows.")

    # Confusion matrices
    print("\n=== Confusion matrices ===", flush=True)
    cm_path = args.output_dir / "confusion_matrices.json"
    if args.skip_existing and cm_path.exists():
        print(f"  --skip-existing: {cm_path} already present.", flush=True)
    else:
        cm_dict = compute_confusion_matrices(entries)
        if cm_dict:
            with open(cm_path, "w") as f:
                json.dump(cm_dict, f, indent=2)
            print(f"  Saved {len(cm_dict)} matrices → {cm_path}")

    # Forecasting metrics (TSFM only)
    print("\n=== Forecasting metrics (TSFM only) ===", flush=True)
    fc_path = args.output_dir / "forecasting_metrics.csv"
    if args.skip_existing and fc_path.exists():
        print(f"  --skip-existing: {fc_path} already present.", flush=True)
    else:
        fc_df = compute_forecasting_metrics(entries)
        if not fc_df.empty:
            fc_df.to_csv(fc_path, index=False)
            print(f"  Saved {len(fc_df)} rows → {fc_path}")
            print("\nSummary (MAE by model × horizon, averaged across symbols):")
            pivot = fc_df.pivot_table(
                values="mae", index="model", columns="horizon", aggfunc="mean"
            )
            print(pivot.round(6).to_string())
        else:
            print("  No TSFM forecasting data (need pred_mid_smooth / actual_mid_smooth columns).")

    # Model Confidence Set
    print("\n=== Model Confidence Set ===", flush=True)
    mcs_path = args.output_dir / "mcs_results.csv"
    if args.skip_existing and mcs_path.exists():
        print(f"  --skip-existing: {mcs_path} already present.", flush=True)
    else:
        try:
            alphas = tuple(
                float(s) for s in str(args.mcs_alpha).split(",") if s.strip()
            )
        except ValueError as exc:
            raise SystemExit(f"--mcs-alpha must be comma-separated floats, got {args.mcs_alpha!r}: {exc}")
        if not alphas:
            raise SystemExit("--mcs-alpha must specify at least one significance level")
        print(f"  Significance levels: {alphas}; IID benchmark: {args.include_iid_benchmark}")
        mcs_df = compute_mcs(
            entries,
            alphas=alphas,
            include_iid_benchmark=args.include_iid_benchmark,
        )
        if not mcs_df.empty:
            mcs_df.to_csv(mcs_path, index=False)
            print(f"  Saved {len(mcs_df)} rows → {mcs_path}")
            membership_cols = [c for c in mcs_df.columns if c.startswith("in_mcs_")]
            for col in membership_cols:
                counts = mcs_df[mcs_df[col]].groupby("model").size().sort_values(ascending=False)
                print(f"\nModels in MCS by '{col}' (count of (symbol, horizon) cells):")
                print(counts.to_string())
            if args.include_iid_benchmark:
                bench = mcs_df[mcs_df["model"] == "iid_benchmark"]
                if not bench.empty:
                    n_cells = len(bench)
                    for col in membership_cols:
                        pred_detected = int((~bench[col]).sum())
                        print(
                            f"\nPredictability detected ({col} rejects IID benchmark): "
                            f"{pred_detected}/{n_cells} (symbol, horizon) cells"
                        )
        else:
            print("  Not enough models for MCS comparison.")

    # Diebold-Mariano pairwise tests
    print("\n=== Diebold-Mariano pairwise tests ===", flush=True)
    dm_path = args.output_dir / "dm_pairwise.csv"
    if args.skip_existing and dm_path.exists():
        print(f"  --skip-existing: {dm_path} already present.", flush=True)
    else:
        dm_df = compute_dm_pairwise(entries)
        if not dm_df.empty:
            dm_df.to_csv(dm_path, index=False)
            print(f"  Saved {len(dm_df)} rows → {dm_path}")
            sig_count = dm_df["significant_5pct"].sum()
            print(f"  {sig_count}/{len(dm_df)} pairs significantly different at 5% level.")
        else:
            print("  Not enough models for pairwise comparison.")

    # Aggregate deep training logs (optional artifacts)
    print("\n=== Training logs (deep) ===", flush=True)
    th_path = args.output_dir / "training_history.csv"
    rm_path = args.output_dir / "run_metadata.csv"
    if args.skip_existing and th_path.exists() and rm_path.exists():
        print(f"  --skip-existing: {th_path} and {rm_path} already present.", flush=True)
    else:
        aggregate_training_logs(args.results_dir, args.output_dir)

    print(f"\nAll evaluation outputs saved to {args.output_dir}/")

    # Final summary of unreadable / missing prediction files
    if _READ_FAILED:
        print(
            f"\n=== {len(_READ_FAILED)} prediction file(s) could NOT be read ===",
            flush=True,
        )
        failed_log_path = args.output_dir / "failed_reads.txt"
        with open(failed_log_path, "w", encoding="utf-8") as fh:
            for key in sorted(_READ_FAILED):
                # find matching entries for nicer reporting
                match = next(
                    (
                        e for e in entries
                        if _entry_cache_key(e) == key
                    ),
                    None,
                )
                if match is not None:
                    line = (
                        f"  {match['model']:30s}  {match['signal']:7s}  "
                        f"{match['symbol']:6s}  {key}"
                    )
                else:
                    line = f"  {key}"
                print(line, flush=True)
                fh.write(line.lstrip() + "\n")
        print(
            f"  (Same list written to {failed_log_path}; "
            "those entries were skipped — the rest of the evaluation is complete.)",
            flush=True,
        )


if __name__ == "__main__":
    main()
