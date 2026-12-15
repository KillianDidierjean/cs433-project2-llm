#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

for step in 100 200 300 400 500; do
    evaluate "rl:s13_mixed_rl_step1400_continue:$step" "s13_mixed_rl_step${step}_eval"
done
