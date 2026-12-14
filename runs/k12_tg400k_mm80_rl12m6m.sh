#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
SFT_TAG="k12_sft_tg400k_mm80"
RL_TAG="k12_tg400k_mm80_rl12m6m"

mkdir -p "$NANOCHAT_BASE_DIR" results
source .venv/bin/activate

python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=12e6 --code-tokens=6e6 \
    --save-every=25

echo "================ RL FINAL ================"
python -m scripts.evaluate \
    --model rl:$RL_TAG \
    --output results/${RL_TAG}.json \
    --save-outputs results/${RL_TAG}_outputs.jsonl

for STEP in 150 200 250 300 350; do
    if [ -f "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG/model_$(printf '%06d' $STEP).pt" ]; then
        echo "================ RL STEP $STEP ================"
        python -m scripts.evaluate \
            --model rl:${RL_TAG}:${STEP} \
            --output results/${RL_TAG}_step${STEP}.json
    fi
done