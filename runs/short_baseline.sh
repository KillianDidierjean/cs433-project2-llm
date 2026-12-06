#!/bin/bash
# =============================================================================
# CS-433 baseline experiment runner
# =============================================================================

set -e

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-fd12_baseline}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_DATA_PREP="${SKIP_DATA_PREP:-}"
SKIP_TOKENIZER="${SKIP_TOKENIZER:-}"
mkdir -p "$NANOCHAT_BASE_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log "Starting baseline runner"
log "NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR"
log "NPROC=$NPROC"
log "TAG=$TAG"
log "SFT_TAG=$SFT_TAG"

# Python environment
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -m"
    SEP=""
fi

if [ -z "$SKIP_DATA_PREP" ]; then
    log "Starting data preparation"
    python -u -m scripts.prepare_data --config configs/data/baseline.json
    log "Data preparation completed"
else
    log "Skipping data preparation"
fi

# -------------------------------------------------------------------------
# Tokenizer
# -------------------------------------------------------------------------

if [ -z "$SKIP_TOKENIZER" ]; then
    log "Starting tokenizer training"
    python -u -m scripts.tok_train
    log "Tokenizer training completed"
else
    log "Skipping tokenizer training"
fi

# -------------------------------------------------------------------------
# Base pretraining (always runs)
# -------------------------------------------------------------------------

log "Starting base pretraining"

$LAUNCH scripts.base_train $SEP \
    --depth=12 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=$TAG \
    --run=$WANDB_RUN

log "Base pretraining completed"

# -------------------------------------------------------------------------
# Supervised fine-tuning
# -------------------------------------------------------------------------

log "Starting supervised fine-tuning"

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run=$WANDB_RUN

log "Supervised fine-tuning completed"

# -------------------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------------------

log "Starting evaluation"

mkdir -p results

$LAUNCH scripts.evaluate $SEP \
    --model sft:$SFT_TAG \
    --output "results/${SFT_TAG}.json"

log "Evaluation completed"

# -------------------------------------------------------------------------
# Submission
# -------------------------------------------------------------------------

log "Generating submission"

python -u -m scripts.make_submission \
    --model sft:$SFT_TAG \
    --runner runs/short_baseline.sh \
    --out submission_baseline

log "Submission generated"
log "Baseline runner completed successfully"