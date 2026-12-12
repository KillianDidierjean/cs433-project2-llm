#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

BASE_TAG="k12_d13_fm60_cp40_4838"
SFT_TAG="k12_sft300"
RL_TAG="k12_sft300_rl40m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_sft \
    --model-tag=$BASE_TAG --model-step=4838 \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:24,mbpp:32,tinygsm:4,smoltalk:3.2" \
    --init-lr-frac=0.4 \
    --num-iterations=300 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=100

python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --model-step=300 \
    --output-tag=$RL_TAG \
    --math-tokens=4e7 --code-tokens=4e7 \
    --save-every=100

python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl