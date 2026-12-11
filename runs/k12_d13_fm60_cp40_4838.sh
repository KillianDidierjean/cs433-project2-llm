#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-k12_d13_fm60_cp40_4838}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
    python -m scripts.prepare_data --config configs/data/k_data_large.json --only finemath,codeparrot

    $LAUNCH scripts.base_train $SEP \
        --depth=13 --max-seq-len=1024 --window-pattern=L \
        --mixture=configs/mixtures/k04_fm60_cp40.json \
        --num-iterations=4838 --batch-size=512 --device-batch-size=32 \
        --save-every=1000 \
        --model-tag=$TAG
fi

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25

$LAUNCH scripts.evaluate $SEP \
    --model sft:$SFT_TAG \
    --output results/${SFT_TAG}.json \
    --save-outputs results/${SFT_TAG}_outputs.jsonl