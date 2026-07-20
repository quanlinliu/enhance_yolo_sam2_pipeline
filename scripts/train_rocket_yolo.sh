#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="$PROJECT_ROOT/.venv/bin/python"
YOLO_EXECUTABLE="$PROJECT_ROOT/.venv/bin/yolo"
DATA_YAML="$PROJECT_ROOT/datasets/rocket_detect_v37/data.yaml"
BASE_MODEL="$PROJECT_ROOT/models/yolo/yolov8n_base.pt"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

if [[ ! -x "$PYTHON_EXECUTABLE" ]]; then
  echo "Missing project venv: $PYTHON_EXECUTABLE" >&2
  echo "Run: bash scripts/setup_env.sh" >&2
  exit 1
fi

if [[ ! -x "$YOLO_EXECUTABLE" ]]; then
  echo "Missing Ultralytics CLI: $YOLO_EXECUTABLE" >&2
  echo "Run: bash scripts/setup_env.sh" >&2
  exit 1
fi

"$YOLO_EXECUTABLE" detect train \
  model="$BASE_MODEL" \
  data="$DATA_YAML" \
  imgsz=640 \
  epochs=30 \
  batch=8 \
  fraction=0.25 \
  device=mps \
  project="$PROJECT_ROOT/runs/detect" \
  name=rocket_body_yolov8n \
  exist_ok=True

mkdir -p "$PROJECT_ROOT/models/yolo"
cp "$PROJECT_ROOT/runs/detect/rocket_body_yolov8n/weights/best.pt" \
  "$PROJECT_ROOT/models/yolo/rocket_body_yolo11_best.pt"

echo "Saved: $PROJECT_ROOT/models/yolo/rocket_body_yolo11_best.pt"
