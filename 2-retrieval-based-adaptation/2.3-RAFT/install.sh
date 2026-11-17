#!/usr/bin/env bash
# Create the uv environment for the RAFT pipeline.
# Usage:  ./install_env.sh [rocm|cuda] [env_dir]     (defaults: rocm, .venv)
set -euo pipefail

BACKEND="${1:-rocm}"
export UV_PROJECT_ENVIRONMENT="${2:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
cd "$(dirname "${BASH_SOURCE[0]}")"

command -v uv >/dev/null || { echo "uv not found (pip install uv)"; exit 1; }
case "$BACKEND" in rocm|cuda) ;; *) echo "backend must be rocm or cuda"; exit 1;; esac

EXTRAS=(--extra "$BACKEND" --extra data --extra eval)
[ "${WITH_WANDB:-0}" = "1" ]     && EXTRAS+=(--extra tracking)

echo ">> uv sync (python $PYTHON_VERSION, backend $BACKEND)"
uv sync --python "$PYTHON_VERSION" "${EXTRAS[@]}"
uv pip install deepspeed

echo ">> Sanity check"
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
import torch, transformers, lightning, peft
print("torch", torch.__version__, "| hip", torch.version.hip, "| cuda", torch.version.cuda,
      "| gpu available:", torch.cuda.is_available())
print("transformers", transformers.__version__, "| lightning", lightning.__version__, "| peft", peft.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except ImportError:
    print("flash_attn NOT installed -> run training with RAFT_STRICT_SDPA=1")
PY
echo ">> Done. source $UV_PROJECT_ENVIRONMENT/bin/activate   (or: uv run python train.py ...)"