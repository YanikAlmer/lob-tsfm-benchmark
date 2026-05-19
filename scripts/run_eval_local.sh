#!/usr/bin/env bash
# Run the unified evaluation locally on an M1/M2 Mac (or any local box).
#
# Prereqs:
#   1. Sync the Colab results to local disk first, e.g.:
#        rsync -avh --info=progress2 \
#          "/Volumes/GoogleDrive/My Drive/Bachelor-Thesis/results/" \
#          ./results/
#      (or use `rclone copy gdrive:Bachelor-Thesis/results ./results -P` if rclone is configured)
#   2. python -m venv .venv && source .venv/bin/activate
#      pip install -r requirements_eval.txt
#
# Usage:
#   bash scripts/run_eval_local.sh                  # full run
#   bash scripts/run_eval_local.sh --skip-bootstrap # quick smoke run
#   bash scripts/run_eval_local.sh --skip-existing  # resume after crash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

RESULTS_DIR="${RESULTS_DIR:-./results}"
OUTPUT_DIR="${OUTPUT_DIR:-./results/evaluation}"

# Default to a 5-min checkpoint cadence and resume-on-restart.
# Pass extra flags through, e.g. --bootstrap-n 500 or --only-model-family deep
python scripts/evaluate.py \
  --results-dir "$RESULTS_DIR" \
  --output-dir  "$OUTPUT_DIR" \
  --checkpoint-interval 300 \
  "$@"
