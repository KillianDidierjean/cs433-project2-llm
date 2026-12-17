# EPFL CS-433 Project 2, Option A: Compute-Limited LLM Training for Math & Code

This is the repository for our team's Project 2, Option A, for EPFL CS-433 (Fall 2026). The goal of this project is to determine the most effective allocation of a fixed compute budget (*B* = 3 × 10<sup>18</sup> FLOPs) for training a language model from scratch on math and Python coding tasks.

**Final submission summary:** 13-layer Transformer (`rl:k12_tg400k_mm80_rl8m4m:150`), **42.68% (±1.75% SE)** validation accuracy using **97.42%** of *B* (2.923 × 10<sup>18</sup> FLOPs, *C*<sub>data</sub> = 0).

## What to run

### 1. Pull checkpoint & activate environment
Our final checkpoint is stored via Git LFS. From the repository root, run:
```bash
git lfs pull
uv sync
source .venv/bin/activate
```

### 2. Evaluate the submission & check FLOPs
```bash
python -m scripts.evaluate --submission submission/
python -m scripts.check_flops --depth 13 --max-seq-len 1024
```

### 3. Reproduce from scratch
To rebuild all datasets, pretrain, SFT, RL, and package `submission/` from scratch (~8.6 GPU-hours on a single NVIDIA L40S):
```bash
bash runs/experiment.sh
```

## Code explanation
We started from the course starter repository and added our own run scripts and data configurations.

### `submission/` folder
- `submission.json`: submission manifest pointing to `policy/`, the data card, the data manifest, and the runner.
- `policy/model_000150.pt`: final model checkpoint (stored via Git LFS; run `git lfs pull` first).
- `policy/meta_000150.json`: model configuration and full cumulative compute ledger (`97.42%` of $B$).
- `policy/tokenizer/`: unchanged fixed 32,768-token BPE tokenizer from the starter repository (`tokenizer.pkl` and `token_bytes.pt`, with `.pt` stored via Git LFS).
- `data_card.json`: record of all 10 data sources, document counts, and decontamination counts used for the final model.
- `data_manifest.json`: SHA-256 fingerprints and metadata for all prepared datasets.
- `experiment.sh`: copy of the self-contained experiment runner (also in `runs/experiment.sh`).

### `tasks/`, `solvers/`, `nanochat/`, `data/` folders
Unchanged from the starter repository (zero locked files modified).

### `scripts/` folder
We added `score_codeparrot.py`, which was used during exploratory neural filtering (unused in the final model, kept for reference).

### `runs/` folder
Contains all team experiment scripts (`.sh` and `.slurm`), prefixed by author initial and experiment number (`k*`, `f*`, `s*`). `.slurm` scripts target EPFL's SCITAS Kuma cluster (e.g., `sbatch runs/<script>.slurm`). **The final end-to-end runner is `runs/experiment.sh`.** Run all scripts from the repository root.

### `configs/data/` and `configs/mixtures/` folders
Data preparation and mixture JSON configs invoked by scripts in `runs/`.

### `results/` folder
Saved validation evaluation JSON outputs, following the same naming convention as `runs/`.

### `k_filters.py` and `my_filters.py`
Exploratory pretraining data filters, not used in the final submission (unfiltered 60:40 FineMath/CodeParrot performed best), kept for reference.

### `uv.lock`
Includes additional hashing/filtering dependencies used during exploration (`uv sync` installs the full environment).

## Authors
Killian Didierjean, Simon Streuli, Ferdinand Chiu

### Mentor
Liangze Jiang
