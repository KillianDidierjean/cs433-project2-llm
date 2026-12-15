#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

SFT_TAG="k12_d13_fm60_cp40_4838"
RL_TAG="k12_sft85_rl40m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --model-step=85 \
    --output-tag=$RL_TAG \
    --math-tokens=4e7 --code-tokens=4e7 \
    --save-every=100

python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl