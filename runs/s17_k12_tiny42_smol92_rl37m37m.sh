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
    --model-tag k12_d13_fm60_cp40_4838 --model-step 4838 \
    --output-tag s17_k12_tiny42_smol92_sft --mixture "$mix" --init-lr-frac 0.4 \
    --num-iterations 300 --batch-size 512 --device-batch-size 32 --max-seq-len 1024 \
    --load-optimizer 1 --val-every -1 --warmup-ratio 0 --warmdown-ratio 0.5 \
    --final-lr-frac 0

evaluate sft:s17_k12_tiny42_smol92_sft:300 s17_k12_tiny42_smol92_sft_step300

"$python" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag s17_k12_tiny42_smol92_sft --model-step 300 \
    --output-tag s17_k12_tiny42_smol92_rl37m37m --math-tokens 37000000 \
    --code-tokens 37000000 --save-every 50

evaluate_rl_saves s17_k12_tiny42_smol92_rl37m37m closest --budget 1 10000000 20000000 30000000 35000000
