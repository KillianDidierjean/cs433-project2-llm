#!/bin/bash
#SBATCH --job-name=f08_d8_fm60_cp40_b256
#SBATCH --output=logs/slurmf08_-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00

set -e
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1

bash runs/f08_d8_fm60_cp40_b256.sh