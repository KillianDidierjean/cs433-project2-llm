#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s15_k11_s4000_tiny42_smol92 --model-step 300 \
    --output-tag s16_k11_tiny42_smol92_mixedrl --math-tokens 50000000 \
    --code-tokens 50000000 --save-every 50

evaluate_rl_saves s16_k11_tiny42_smol92_mixedrl closest 38326100:38316377 40311561:40338975
