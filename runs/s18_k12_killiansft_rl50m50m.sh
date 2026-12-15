#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag k12_sft_tg400k_mm80 --model-step 349 \
    --output-tag s18_k12_killiansft_rl50m50m --math-tokens 50000000 \
    --code-tokens 50000000 --save-every 50

evaluate_rl_saves s18_k12_killiansft_rl50m50m closest --budget 1.05 6000000 10000000 20000000 30000000 37000000 40000000
