#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s10_k11_s4000_sft75 --model-step 75 \
    --output-tag s12_k11_s4000_sft75_rlmath50m --math-tokens 50000000 --code-tokens 0

evaluate rl:s12_k11_s4000_sft75_rlmath50m s12_k11_s4000_sft75_rlmath50m
