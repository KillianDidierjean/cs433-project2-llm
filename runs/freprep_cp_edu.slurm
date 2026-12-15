#!/bin/bash
#SBATCH --job-name=freprepare_cp_edu
#SBATCH --partition=l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/freprepare_cp_edu%j.out

set -euo pipefail

# Go to repository root
cd "$SLURM_SUBMIT_DIR"

# Set nanochat data directory
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export PYTHONUNBUFFERED=1

# Set up Python environment
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra cpu
source .venv/bin/activate

echo "Preparing datasets from cp_edu.json"
echo "Nanochat directory: $NANOCHAT_BASE_DIR"
echo "Start time: $(date)"

# Prepare all sources defined in the config
python -m scripts.prepare_data --config configs/data/cp_edu.json

echo "Data preparation completed: $(date)"