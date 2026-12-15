#!/bin/bash
# runs/experiment.sh: rebuilds our submitted model from scratch (42.68 val, 97.42% of B).

set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

uv sync --extra gpu && source .venv/bin/activate
NPROC="${NPROC:-1}"
if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -m"
    SEP=""
fi

TAG="d13_final"
SFT_TAG="d13_final_sft"
RL_TAG="d13_final_rl"
mkdir -p "$NANOCHAT_BASE_DIR" results

# Step 1: data
python -m scripts.prepare_data --config configs/data/final.json
python -m scripts.prepare_data --rl

# Step 2: tokenizer (fixed)
python -m scripts.tok_train

# Step 3: pretraining (d13, 0/60/40 FineMath/CodeParrot, 4838 steps = 90.53% B)
$LAUNCH scripts.base_train $SEP \
    --depth=13 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/final.json \
    --num-iterations=4838 --batch-size=512 --device-batch-size=32 \
    --save-every=1000 --model-tag=$TAG

# Step 4: Rich single-pass SFT (6.53% B)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --model-step=4838 --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm_400k:1,metamathqa:0.80,smoltalk:1" \
    --num-iterations=-1 --batch-size=512 --device-batch-size=16 \
    --val-every=0 --save-every=50

# Step 5: Fast-cooling asymmetric mixed RL (8M math + 4M code; step 150 = 0.36% B)
$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=8e6 --code-tokens=4e6 --save-every=25

# Step 6: evaluation on the validation suite
$LAUNCH scripts.evaluate $SEP \
    --model rl:${RL_TAG}:150 \
    --output results/${RL_TAG}_step150.json \
    --save-outputs results/${RL_TAG}_step150_outputs.jsonl

# Step 7: packaging
python -m scripts.make_submission \
    --model rl:${RL_TAG}:150 \
    --runner runs/experiment.sh \
    --out submission/