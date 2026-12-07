#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

if [ -f requirements.txt ] || [ -f pyproject.toml ]; then
  if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 .venv 2>/dev/null || uv venv .venv
    elif command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv .venv
    else
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
      uv venv --python 3.12 .venv 2>/dev/null || uv venv .venv
    fi
    if command -v uv >/dev/null 2>&1; then
      if [ -f requirements.txt ]; then
        uv pip install --python .venv/bin/python -r requirements.txt
      elif [ -f pyproject.toml ] && grep -q '^\[build-system\]' pyproject.toml; then
        uv pip install --python .venv/bin/python -e .
      fi
    else
      .venv/bin/python -m pip install --upgrade pip
      if [ -f requirements.txt ]; then
        .venv/bin/python -m pip install -r requirements.txt
      elif [ -f pyproject.toml ] && grep -q '^\[build-system\]' pyproject.toml; then
        .venv/bin/python -m pip install -e .
      fi
    fi
  fi
  printf '本地 Python 环境已就绪：%s\n' "$ROOT/.venv"
fi

if [ -f package.json ] && [ ! -d node_modules ]; then
  if [ -f package-lock.json ]; then
    npm ci
  else
    npm install
  fi
fi
