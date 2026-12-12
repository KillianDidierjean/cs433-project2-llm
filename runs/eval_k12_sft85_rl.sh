#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

mkdir -p results
source .venv/bin/activate

for step in 200 300; do
    echo "================ k12_sft85_rl40m STEP ${step} ================"
    python -m scripts.evaluate \
        --model rl:k12_sft85_rl40m:${step} \
        --output results/k12_sft85_rl40m_step${step}.json
done