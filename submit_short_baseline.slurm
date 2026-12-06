#!/bin/bash
#SBATCH --job-name=short_baseline
#SBATCH --output=slurm-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00

set -e
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export SKIP_DATA_PREP=1
export SKIP_TOKENIZER=1
export PYTHONUNBUFFERED=1

bash runs/short_baseline.sh