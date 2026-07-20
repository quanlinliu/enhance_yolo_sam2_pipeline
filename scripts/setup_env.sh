#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
WHEELHOUSE="$BUNDLE_ROOT/wheelhouse_kylin_linux_py311_cu121"
BUNDLED_PYTHON="$BUNDLE_ROOT/_kylin_runtime/miniconda3/bin/python"
VENV="$PROJECT_ROOT/.venv"

cd "$PROJECT_ROOT"

if [[ -x "$BUNDLED_PYTHON" ]]; then
  PYTHON_BOOTSTRAP="$BUNDLED_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BOOTSTRAP="$(command -v python3)"
else
  echo "Python 3 is not available." >&2
  echo "For the offline Kylin package, run: bash ../01_install_python_kylin.sh" >&2
  exit 1
fi

if [[ -e "$VENV" && ! -x "$VENV/bin/python" ]]; then
  BACKUP="$PROJECT_ROOT/.venv.before-rebuild-$(date +%Y%m%d-%H%M%S)"
  mv "$VENV" "$BACKUP"
  echo "Preserved unusable virtual environment at: $BACKUP"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON_BOOTSTRAP" -m venv "$VENV"
fi

if [[ -d "$WHEELHOUSE" ]]; then
  PIP=("$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE")
  "${PIP[@]}" --upgrade pip setuptools wheel
  "${PIP[@]}" "torch==2.5.1+cu121" "torchvision==0.20.1+cu121"
  "${PIP[@]}" opencv-python-headless numpy Pillow PyYAML hydra-core iopath \
    matplotlib requests psutil polars nvidia-ml-py ultralytics-thop
  "${PIP[@]}" --no-deps "ultralytics==8.4.101"
else
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install torch torchvision opencv-python-headless \
    numpy Pillow PyYAML hydra-core iopath matplotlib requests psutil polars \
    nvidia-ml-py ultralytics-thop
  "$VENV/bin/python" -m pip install --no-deps "ultralytics==8.4.101"
fi

echo "Project environment ready: $VENV"
