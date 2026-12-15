#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag k04_d8_fm60_cp40 --model-step 85 --output-tag s04_k04_default_rlmath \
    --math-tokens 2000000 --code-tokens 0

evaluate rl:s04_k04_default_rlmath s04_k04_default_rlmath
