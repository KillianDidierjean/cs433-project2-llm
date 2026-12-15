#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

BASE_TAG="k12_d13_fm60_cp40_4838"
SFT_TAG="k12_sft_mega1"
RL_TAG="k12_mega1_rl20m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

# Combined winning SFT
python -m scripts.chat_sft \
    --model-tag=$BASE_TAG --model-step=4838 \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:6,mbpp:16,tinygsm_200k:1,metamathqa:1.0,smoltalk:0.2" \
    --load-optimizer=0 --warmup-ratio=0.05 \
    --num-iterations=-1 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=50

# Evaluate pure SFT checkpoint BEFORE RL
python -m scripts.evaluate \
    --model sft:$SFT_TAG \
    --output results/${SFT_TAG}.json \
    --save-outputs results/${SFT_TAG}_outputs.jsonl

# Stabilized mixed RL (20M math + 20M code)
python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG \
    --output-tag=$RL_TAG \
    --math-tokens=2e7 --code-tokens=2e7 \
    --save-every=50

# Evaluate final RL checkpoint
python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl