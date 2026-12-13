#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
SFT_TAG="k12_sft_tg200k_mm80"
RL_TAG="k12_mm80_rl8m4m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=8e6 --code-tokens=4e6 \
    --save-every=25

python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl