#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

# Select the recorded restart point by math/code token counts on the direct run.
selection=$(rl_saves s16_k11_tiny42_smol92_mixedrl restart 38326100:38316377)
read -r step math code parent_math parent_code <<< "$selection"

"$python" -m scripts.chat_rl --device-type cuda --source rl \
    --model-tag s16_k11_tiny42_smol92_mixedrl --model-step "$step" \
    --output-tag s16_k11_tiny42_smol92_rl_restart --math-tokens "$math" \
    --code-tokens "$code" --save-every 25

evaluate_rl_saves s16_k11_tiny42_smol92_rl_restart closest --offset "$parent_math:$parent_code" --step 100 40311561:40338975
