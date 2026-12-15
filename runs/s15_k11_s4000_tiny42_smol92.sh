#!/usr/bin/env bash
# Run from the repository root on one CUDA GPU.
set -euo pipefail
source runs/lib/simon_posttrain.sh

prepare_s15_data tinygsm_s15_42k,smoltalk_s15_92k

mix=gsm8k:6,mbpp:8,tinygsm_s15_42k:1,smoltalk_s15_92k:0.8
part="$mix"
for ((copy = 1; copy < 4; copy++)); do
    mix="$mix,$part"
done
"$python" -m scripts.chat_sft --device-type cuda --source base \
    --model-tag k11_d13_fm60_cp40 --model-step 4000 \
    --output-tag s15_k11_s4000_tiny42_smol92 --mixture "$mix" --init-lr-frac 0.4 \
    --num-iterations 300 --batch-size 512 --device-batch-size 32 --max-seq-len 1024 \
    --load-optimizer 1 --val-every -1 --warmup-ratio 0 --warmdown-ratio 0.5 \
    --final-lr-frac 0

evaluate sft:s15_k11_s4000_tiny42_smol92 s15_k11_s4000_tiny42_smol92
