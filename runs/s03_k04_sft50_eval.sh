#!/usr/bin/env bash
# From the repo root on one CUDA GPU.
# Use a cache with the matching tokenizer and prepared inputs for the parent checkpoint.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

tag=s03_k04_sft50_eval

.venv/bin/python -m scripts.evaluate --device-type cuda \
    --model sft:k04_d8_fm60_cp40:50 --batch-size 256 \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
