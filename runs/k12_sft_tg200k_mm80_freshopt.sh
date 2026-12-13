#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
TAG="k12_d13_fm60_cp40_4838"
SFT_TAG="k12_sft_tg200k_mm80_freshopt"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_sft \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm_200k:1,metamathqa:0.80,smoltalk:1" \
    --num-iterations=-1 --batch-size=512 --device-batch-size=16 \
    --load-optimizer=0 --warmup-ratio=0.05 \
    --eval-every=-1 --val-every=-1 --save-every=-1

python -m scripts.evaluate \
    --model sft:$SFT_TAG \
    --output results/${SFT_TAG}.json \
    --save-outputs results/${SFT_TAG}_outputs.jsonl