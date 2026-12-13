#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

BASE_TAG="k12_d13_fm60_cp40_4838"
SFT_TAG="k12_sft_tg200k_mm40_mc50"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

# adding magicoder to k12_sft_tinygsm200k_mm40 test
python -m scripts.chat_sft \
    --model-tag=$BASE_TAG --model-step=4838 \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm_200k:1,metamathqa:0.40,magicoder:0.5,smoltalk:1" \
    --num-iterations=-1 --batch-size=512 --device-batch-size=16 \
    --val-every=0 --save-every=50

python -m scripts.evaluate \
    --model sft:$SFT_TAG \
    --output results/${SFT_TAG}.json \
    --save-outputs results/${SFT_TAG}_outputs.jsonl