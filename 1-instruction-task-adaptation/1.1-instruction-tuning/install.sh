#!/usr/bin/env bash
# Create the uv environment for the full fine-tuning (instruction tuning) demo.
# Usage:  ./install.sh [rocm|cuda] [env_dir]     (defaults: cuda, .venv)
# Env var: PYTHON_VERSION (default 3.11)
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
import torch
print("torch", torch.__version__, "| hip", torch.version.hip, "| cuda", torch.version.cuda,
      "| gpu available:", torch.cuda.is_available())
import transformers, datasets, trl, peft, bitsandbytes, sklearn, accelerate
import hydra, omegaconf
from importlib.metadata import version as v
print("transformers", v("transformers"), "| datasets", v("datasets"),
      "| trl", v("trl"), "| peft", v("peft"), "| bitsandbytes", v("bitsandbytes"))
print("hydra-core", v("hydra-core"), "| omegaconf", v("omegaconf"))
PY
echo ">> Done. source $UV_PROJECT_ENVIRONMENT/bin/activate   (or: uv run jupyter lab ...)"
