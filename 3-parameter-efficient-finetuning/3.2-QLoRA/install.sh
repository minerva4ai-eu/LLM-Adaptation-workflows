#!/usr/bin/env bash
# Create the uv environment for the QLoRA pipeline.
# Usage: ./install.sh [rocm|cuda] [env_dir]     (defaults: cuda, .venv)
set -euo pipefail

BACKEND="${1:-cuda}"
export UV_PROJECT_ENVIRONMENT="${2:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
cd "$(dirname "${BASH_SOURCE[0]}")"

command -v uv >/dev/null || { echo "uv not found (pip install uv)"; exit 1; }
case "$BACKEND" in rocm|cuda) ;; *) echo "backend must be rocm or cuda"; exit 1;; esac

EXTRAS=(--extra "$BACKEND")

echo ">> uv sync (python $PYTHON_VERSION, backend $BACKEND)"
uv sync --python "$PYTHON_VERSION" "${EXTRAS[@]}"

echo ">> Sanity check"
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
import torch, transformers, peft, trl, datasets, bitsandbytes
print("torch", torch.__version__, "| hip", torch.version.hip, "| cuda", torch.version.cuda,
      "| gpu available:", torch.cuda.is_available())
from importlib.metadata import version as v
print("transformers", v("transformers"), "| datasets", v("datasets"),
      "| trl", v("trl"), "| peft", v("peft"), "| bitsandbytes", v("bitsandbytes"))

PY
echo ">> Done. source $UV_PROJECT_ENVIRONMENT/bin/activate"
