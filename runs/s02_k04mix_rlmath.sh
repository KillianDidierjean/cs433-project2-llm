#!/usr/bin/env bash
# From the repo root on one CUDA GPU.
# Use a cache with the matching tokenizer and prepared inputs for the parent checkpoint.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

tag=s02_k04mix_rlmath

# Reuse the fixed RL problem sets prepared by s01_rl_math.sh.
.venv/bin/python -m scripts.chat_rl --device-type cuda \
    --source sft --model-tag s02_k04_mathmix --model-step 77 \
    --output-tag "$tag" --math-tokens 2000000 --code-tokens 0
.venv/bin/python -m scripts.evaluate --device-type cuda \
    --model "rl:$tag" --batch-size 256 \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
