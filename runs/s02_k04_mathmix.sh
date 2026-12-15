#!/usr/bin/env bash
# From the repo root on one CUDA GPU.
# Use a cache with the matching tokenizer and prepared inputs for the parent checkpoint.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

tag=s02_k04_mathmix

# Exploratory SFT mixture trial.
.venv/bin/python -m scripts.chat_sft --device-type cuda \
    --source base --model-tag k04_d8_fm60_cp40 --model-step 3200 \
    --output-tag "$tag" --init-lr-frac 0.8 \
    --mixture="gsm8k:6,mbpp:8,tinygsm:1,smoltalk:0.8" \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --load-optimizer=1 --val-every=-1
.venv/bin/python -m scripts.evaluate --device-type cuda \
    --model "sft:$tag" --batch-size 256 \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
