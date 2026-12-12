#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

mkdir -p results
source .venv/bin/activate

echo "================ SFT PARENT (step 300, BEFORE RL) ================"
python -m scripts.evaluate \
    --model sft:k12_sft300:300 \
    --output results/k12_sft300_eval.json

for step in 100 200 300 400 500 600; do
    echo "================ RL CHECKPOINT STEP ${step} ================"
    python -m scripts.evaluate \
        --model rl:k12_sft300_rl40m:${step} \
        --output results/k12_sft300_rl40m_step${step}.json
done