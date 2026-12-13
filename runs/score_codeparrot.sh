#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

source .venv/bin/activate
python -c "import transformers" 2>/dev/null || uv pip install transformers
python scripts/score_codeparrot.py