#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s10_k11_s4000_sft300 --model-step 300 \
    --output-tag s14_k11_s4000_sft300_mixedrl --math-tokens 50000000 \
    --code-tokens 50000000 --save-every 50

evaluate_rl_saves s14_k11_s4000_sft300_mixedrl bracket 40000000
