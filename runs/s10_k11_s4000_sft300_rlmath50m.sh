#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s10_k11_s4000_sft300 --model-step 300 \
    --output-tag s10_k11_s4000_sft300_rlmath50m --math-tokens 50000000 --code-tokens 0

evaluate rl:s10_k11_s4000_sft300_rlmath50m s10_k11_s4000_sft300_rlmath50m
