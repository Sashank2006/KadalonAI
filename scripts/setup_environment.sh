#!/usr/bin/env bash
# One-shot environment setup for the KadalonAI project.
# Creates a venv, installs requirements, and installs the package in editable mode.
#
# Usage:
#   bash scripts/setup_environment.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/venv}"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "[setup] Repo root: $REPO_ROOT"
echo "[setup] Venv dir:  $VENV_DIR"
echo "[setup] Python:    $($PYTHON_BIN --version)"

if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Creating virtual environment..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "[setup] Virtual environment already exists, reusing."
fi

# shellcheck disable=SC1091
if [ -f "$VENV_DIR/bin/activate" ]; then
  source "$VENV_DIR/bin/activate"
elif [ -f "$VENV_DIR/Scripts/activate" ]; then
  # Windows Git Bash: Scripts/activate instead of bin/activate.
  source "$VENV_DIR/Scripts/activate"
fi

echo "[setup] Upgrading pip..."
python -m pip install --upgrade pip

echo "[setup] Installing requirements..."
pip install -r requirements.txt

echo "[setup] Installing package in editable mode..."
pip install -e .

if [ -f .env.example ] && [ ! -f .env ]; then
  cp .env.example .env
  echo "[setup] Created .env from .env.example. Edit it to override defaults."
fi

echo "[setup] Done. Activate with: source $VENV_DIR/bin/activate"
