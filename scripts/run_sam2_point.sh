#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="$PROJECT_ROOT/.venv/bin/python"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_ENABLE_MPS_FALLBACK=1

if [[ ! -x "$PYTHON_EXECUTABLE" ]]; then
  echo "Missing project venv: $PYTHON_EXECUTABLE" >&2
  echo "Run: bash scripts/setup_env.sh" >&2
  exit 1
fi

"$PYTHON_EXECUTABLE" "$PROJECT_ROOT/src/sam2_point_prompt.py" "$@"
