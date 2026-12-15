#!/usr/bin/env bash
# From the repo root on one CUDA GPU.
# Use a cache with the matching tokenizer and prepared inputs for the parent checkpoint.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

tag=s01_d12_baseline

# Full course baseline, including pretraining.
NPROC=1 WANDB_RUN=dummy TAG="$tag" SFT_TAG="$tag" SKIP_PRETRAIN= \
    bash runs/baseline.sh
