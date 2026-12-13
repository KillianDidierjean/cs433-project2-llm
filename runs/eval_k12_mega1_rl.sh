#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

mkdir -p results
source .venv/bin/activate

for step in 50 100 150; do
    echo "================ k12_mega1_rl20m STEP ${step} ================"
    python -m scripts.evaluate \
        --model rl:k12_mega1_rl20m:${step} \
        --output results/k12_mega1_rl20m_step${step}.json
done