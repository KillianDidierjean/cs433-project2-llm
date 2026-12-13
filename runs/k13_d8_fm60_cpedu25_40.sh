#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

TAG="k13_d8_fm60_cpedu25_40"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

# d8 test swapping codeparrot for cp_edu25
python -m scripts.base_train \
    --depth=8 --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,cp_edu25:0.4" \
    --num-iterations=3200 --device-batch-size=16 \
    --model-tag=$TAG

python -m scripts.chat_sft \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --device-batch-size=16 \
    --val-every=0 --save-every=25

python -m scripts.evaluate \
    --model sft:$TAG \
    --output results/${TAG}.json \
    --save-outputs results/${TAG}_outputs.jsonl