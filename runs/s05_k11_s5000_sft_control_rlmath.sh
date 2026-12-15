#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s05_k11_s5000_sft_control --model-step 75 \
    --output-tag s05_k11_s5000_sft_control_rlmath --math-tokens 2000000 \
    --code-tokens 0

evaluate rl:s05_k11_s5000_sft_control_rlmath s05_k11_s5000_sft_control_rlmath
