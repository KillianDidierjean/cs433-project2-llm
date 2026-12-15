# Sourced by Simon's one-GPU experiments. Use a cache holding the recorded
# parent checkpoints, matching tokenizer, and the prepared SFT and RL sources.
# For a rerun, use a separate cache and RESULTS_DIR to keep the published outputs.
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the experiment cache.}"
export NANOCHAT_BASE_DIR
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

python="${PYTHON_BIN:-.venv/bin/python}"
results_dir="${RESULTS_DIR:-results}"
mkdir -p "$results_dir"

evaluate() {
    local model=$1 name=$2
    "$python" -m scripts.evaluate --device-type cuda --model "$model" --batch-size 256 \
        --output "$results_dir/$name.json" --save-outputs "$results_dir/${name}_outputs.jsonl"
}

prepare_s15_data() {
    "$python" -m scripts.prepare_data --config configs/data/s15_data.json --num-workers 8 --only "$1"
}

rl_saves() {
    local tag=$1
    shift
    "$python" - "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag" "$@" <<'PY'
import argparse
import json
from pathlib import Path


def token_pair(value):
    math, separator, code = value.partition(":")
    return int(math), int(code if separator else math)


parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("mode", choices=["bracket", "closest", "restart"])
parser.add_argument("--budget", type=float)
parser.add_argument("--offset", type=token_pair, default=(0, 0))
parser.add_argument("--step", type=int)
parser.add_argument("targets", nargs="+", type=token_pair)
args = parser.parse_intermixed_args()

saves = {}
for path in sorted(args.directory.glob("meta_*.json")):
    ledger = json.loads(path.read_text())["compute_ledger"]
    if args.budget is not None and ledger["train_flops"] > 3e18 * args.budget:
        continue
    stage = ledger["stages"][-1]
    step = int(path.stem.split("_")[1])
    saves[step] = (int(stage["math_tokens"]) + args.offset[0],
                   int(stage["code_tokens"]) + args.offset[1])
if not saves:
    parser.exit(1, f"No eligible RL checkpoints in {args.directory}\n")


def closest(target):
    math, code = target
    return min(saves, key=lambda step: abs(saves[step][0] - math) + abs(saves[step][1] - code))


if args.mode == "restart":
    step = closest(args.targets[0])
    math, code = saves[step]
    print(step, 50000000 - math, 50000000 - code, math, code)
else:
    selected = {max(saves)}
    if args.step in saves:
        selected.add(args.step)
    for target in args.targets:
        if args.mode == "closest":
            selected.add(closest(target))
        else:
            before = [step for step, tokens in saves.items()
                      if tokens[0] < target[0] or tokens[1] < target[1]]
            after = [step for step in saves if step not in before]
            if before:
                selected.add(max(before))
            if after:
                selected.add(min(after))
    print(*sorted(selected))
PY
}

evaluate_rl_saves() {
    local tag=$1 steps step
    local -a selected
    shift
    steps=$(rl_saves "$tag" "$@")
    read -r -a selected <<< "$steps"
    for step in "${selected[@]}"; do
        evaluate "rl:$tag:$step" "${tag}_step$step"
    done
}
