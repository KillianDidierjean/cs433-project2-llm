#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

mix=gsm8k:6,mbpp:8,tinygsm:1,smoltalk:0.8
part="$mix"
for ((copy = 1; copy < 14; copy++)); do
    mix="$mix,$part"
done
"$python" -m scripts.chat_sft --device-type cuda --source base \
    --model-tag k11_d13_fm60_cp40 --model-step 4000 --output-tag s11_k11_s4000_sft1000 \
    --mixture "$mix" --init-lr-frac 0.4 --num-iterations 1000 --batch-size 512 \
    --device-batch-size 32 --max-seq-len 1024 --load-optimizer 1 --val-every -1

evaluate sft:s11_k11_s4000_sft1000 s11_k11_s4000_sft1000
