#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/root/autodl-tmp/gazestatenet-refactor}"
cd "$PROJECT_DIR"

python -m pip install --upgrade pip
python -m pip install -r requirements-cloud.txt

mkdir -p data/preprocessed models/weights output logs

python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

echo "Environment ready in $PROJECT_DIR"
