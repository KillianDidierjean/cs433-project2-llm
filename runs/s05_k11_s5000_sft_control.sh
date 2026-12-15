#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

mix=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1
"$python" -m scripts.chat_sft --device-type cuda --source base \
    --model-tag k11_d13_fm60_cp40 --model-step 5000 \
    --output-tag s05_k11_s5000_sft_control --mixture "$mix" --init-lr-frac 0.8 \
    --num-iterations 75 --batch-size 512 --device-batch-size 32 --max-seq-len 1024 \
    --load-optimizer 1 --val-every -1

evaluate sft:s05_k11_s5000_sft_control s05_k11_s5000_sft_control
