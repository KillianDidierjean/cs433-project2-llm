#!/bin/bash
#SBATCH --job-name=f14_d8_fm60_cp40_8shards_filt
#SBATCH --output=logs/slurmf14_d8_fm60_cp40_8shards_filt_%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00

set -e

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-f14_d8_fm60_cp40_8shards_filt}"
SFT_TAG="${SFT_TAG:-${TAG}_sft}"

mkdir -p "$NANOCHAT_BASE_DIR"

# ---------------------------------------------------------------------------
# Python environment
# ---------------------------------------------------------------------------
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

python -m scripts.prepare_data --config configs/data/cp_8shards_filtered.json

# ---------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------
$LAUNCH scripts.base_train $SEP \
    --depth=8 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture="finemath:0.6,codeparrot_8shards_filt:0.4" \
    --num-iterations=3200 \
    --device-batch-size=32 \
    --model-tag="$TAG" \
    --run="$WANDB_RUN"

# ---------------------------------------------------------------------------
# Supervised fine-tuning
# ---------------------------------------------------------------------------
$LAUNCH scripts.chat_sft $SEP \
    --model-tag="$TAG" \
    --output-tag="$SFT_TAG" \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 \
    --save-every=25 \
    --run="$WANDB_RUN"

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
$LAUNCH scripts.evaluate $SEP \
    --model "sft:$SFT_TAG" \
    --output "results/${SFT_TAG}.json"