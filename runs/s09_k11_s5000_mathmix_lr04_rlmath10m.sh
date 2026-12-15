#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s06_k11_s5000_mathmix_lr04 --model-step 75 \
    --output-tag s09_k11_s5000_mathmix_lr04_rlmath10m --math-tokens 10000000 \
    --code-tokens 0

evaluate rl:s09_k11_s5000_mathmix_lr04_rlmath10m s09_k11_s5000_mathmix_lr04_rlmath10m
