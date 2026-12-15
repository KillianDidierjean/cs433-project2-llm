#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

evaluate rl:s12_k11_s4000_sft300_rlmath50m_code50m:1400 s14_samegpu_step1400
evaluate rl:s13_mixed_rl_step1400_continue:100 s14_samegpu_continue100
