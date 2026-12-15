#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

mkdir -p results
source .venv/bin/activate

for STEP in 75 100 125 175; do
    echo "================ STEP $STEP ================"
    python -m scripts.evaluate \
        --model rl:k12_mm80_rl8m4m:$STEP \
        --output results/k12_mm80_rl8m4m_step${STEP}.json
done