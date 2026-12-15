#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
source .venv/bin/activate

python -m scripts.evaluate --submission submission/ --output results/submission_val.json