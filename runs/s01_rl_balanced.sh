#!/usr/bin/env bash
# From the repo root on one CUDA GPU.
# Use a cache with the matching tokenizer and prepared inputs for the parent checkpoint.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

tag=s01_rl_balanced

# Reuse the fixed RL problem sets prepared by s01_rl_math.sh.
.venv/bin/python -m scripts.chat_rl --device-type cuda \
    --source sft --model-tag d12_baseline --model-step 85 \
    --output-tag "$tag" --math-tokens 1000000 --code-tokens 1000000
.venv/bin/python -m scripts.evaluate --device-type cuda \
    --model "rl:$tag" --batch-size 256 \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
