#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
TAG="k12_d13_fm60_cp40_4838"
SFT_TAG="k12_sft_tg600k_mm100_st02"
RL_TAG="k12_tg600k_mm100_st02_rl8m4m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_sft \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:16,tinygsm_600k:1,metamathqa:1.0,smoltalk:0.2" \
    --num-iterations=-1 --batch-size=512 --device-batch-size=16 \
    --eval-every=-1 --val-every=-1 --save-every=-1

echo "================ SFT ONLY ================"
python -m scripts.evaluate \
    --model sft:$SFT_TAG \
    --output results/${SFT_TAG}.json

python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=8e6 --code-tokens=4e6 \
    --save-every=25

echo "================ RL FINAL ================"
python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl

for STEP in 100 150 175 200 225; do
    if [ -f "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG/model_$(printf '%06d' $STEP).pt" ]; then
        echo "================ RL STEP $STEP ================"
        python -m scripts.evaluate \
            --model rl:${RL_TAG}:${STEP} \
            --output results/${RL_TAG}_step${STEP}.json
    fi
done