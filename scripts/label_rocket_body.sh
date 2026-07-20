#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="$PROJECT_ROOT/.venv/bin/python"
IMAGE_DIR="$PROJECT_ROOT/datasets/rocket_body_manual_v1/train/images"
LABEL_DIR="$PROJECT_ROOT/datasets/rocket_body_manual_v1/train/labels"
CLASSES_FILE="$PROJECT_ROOT/datasets/rocket_body_manual_v1/classes.txt"
QT_PLUGIN_DIR="$PROJECT_ROOT/.venv/lib/python3.13/site-packages/PyQt5/Qt5/plugins/platforms"

cd "$PROJECT_ROOT"
mkdir -p "$IMAGE_DIR" "$LABEL_DIR"

if [[ ! -x "$PYTHON_EXECUTABLE" ]]; then
  echo "Missing project venv: $PYTHON_EXECUTABLE" >&2
  echo "Run: bash scripts/setup_env.sh" >&2
  exit 1
fi

if ! "$PYTHON_EXECUTABLE" -m pip show labelImg >/dev/null 2>&1; then
  "$PYTHON_EXECUTABLE" -m pip install labelImg
fi

echo "Image dir: $IMAGE_DIR"
echo "Label dir: $LABEL_DIR"
echo "Class file: $CLASSES_FILE"
echo "In LabelImg, keep format as YOLO and save every image after drawing Rocket Body."

if [[ -d "$QT_PLUGIN_DIR" ]]; then
  export QT_QPA_PLATFORM_PLUGIN_PATH="$QT_PLUGIN_DIR"
fi

if [[ -x "$PROJECT_ROOT/.venv/bin/labelImg" ]]; then
  "$PROJECT_ROOT/.venv/bin/labelImg" "$IMAGE_DIR" "$CLASSES_FILE" "$LABEL_DIR"
else
  "$PYTHON_EXECUTABLE" -m labelImg.labelImg "$IMAGE_DIR" "$CLASSES_FILE" "$LABEL_DIR"
fi
