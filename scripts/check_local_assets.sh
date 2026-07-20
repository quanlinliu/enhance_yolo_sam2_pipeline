#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="$PROJECT_ROOT/.venv/bin/python"

cd "$PROJECT_ROOT"

required_files=(
  "models/yolo/rocket_body_yolo11_best.pt"
  "models/sam2/checkpoints/sam2.1_hiera_small.real.pt"
  "third_party/sam2/build_sam.py"
  "third_party/sam2/sam2_image_predictor.py"
  "third_party/sam2/configs/sam2.1/sam2.1_hiera_s.yaml"
  "configs/paths.yaml"
)

missing=0
for path in "${required_files[@]}"; do
  if [[ ! -s "$path" ]]; then
    echo "MISSING $path" >&2
    missing=1
  elif head -c 80 "$path" | LC_ALL=C grep -q "git-lfs.github.com/spec"; then
    echo "LFS POINTER $path (real model data is missing)" >&2
    missing=1
  else
    size="$(du -h "$path" | awk '{print $1}')"
    echo "OK      $path ($size)"
  fi
done

if [[ ! -x "$PYTHON_EXECUTABLE" ]]; then
  echo "MISSING $PYTHON_EXECUTABLE" >&2
  echo "Run: bash scripts/setup_env.sh" >&2
  missing=1
fi

if [[ "$missing" -ne 0 ]]; then
  exit 1
fi

"$PYTHON_EXECUTABLE" - <<'PY'
import cv2
import numpy
import PIL
import torch
import ultralytics
import yaml

print(f"OK      python deps")
print(f"        torch={torch.__version__}")
print(f"        ultralytics={ultralytics.__version__}")
print(f"        device_mps={torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}")
PY
