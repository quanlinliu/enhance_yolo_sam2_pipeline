#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="$PROJECT_ROOT/.venv/bin/python"

cd "$PROJECT_ROOT"
"$PYTHON_EXECUTABLE" scripts/check_manual_labels.py
