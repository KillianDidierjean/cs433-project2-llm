#!/bin/bash
#SBATCH --job-name=f06_d8_fm_60_cp_40_2term
#SBATCH --output=logs/slurmf06_-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00

set -e
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1

bash runs/f06_d8_fm_60_cp_40_2term.sh