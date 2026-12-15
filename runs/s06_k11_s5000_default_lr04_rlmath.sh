#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s06_k11_s5000_default_lr04 --model-step 75 \
    --output-tag s06_k11_s5000_default_lr04_rlmath --math-tokens 2000000 \
    --code-tokens 0

evaluate rl:s06_k11_s5000_default_lr04_rlmath s06_k11_s5000_default_lr04_rlmath
