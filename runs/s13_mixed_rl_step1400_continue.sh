#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

"$python" -m scripts.chat_rl --device-type cuda --source rl \
    --model-tag s12_k11_s4000_sft300_rlmath50m_code50m --model-step 1400 \
    --output-tag s13_mixed_rl_step1400_continue --math-tokens 11673900 \
    --code-tokens 11683623

evaluate rl:s13_mixed_rl_step1400_continue s13_mixed_rl_step1400_continue
