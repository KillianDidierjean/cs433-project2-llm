#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
TAG="k14_d8_fm60_cp40_wsd20"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.base_train \
    --depth=8 --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" \
    --num-iterations=3200 --batch-size=256 --device-batch-size=32 \
    --warmdown-ratio=0.20 \
    --model-tag=$TAG

python -m scripts.chat_sft \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25

python -m scripts.evaluate \
    --model sft:$TAG \
    --output results/${TAG}.json \
    --save-outputs results/${TAG}_outputs.jsonl