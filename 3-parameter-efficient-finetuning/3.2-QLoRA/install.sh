#!/usr/bin/env bash
# Create the uv environment for the QLoRA pipeline.
# Usage: ./install.sh [rocm|cuda] [env_dir] [--hpc] [--cache-dir <dir>]     
# (defaults: cuda, .venv)
set -euo pipefail

HPC="${HPC:-0}"
CACHE_DIR="${UV_CACHE_DIR:-}"
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hpc)
      HPC=1
      shift
      ;;
    --cache-dir)
      [[ $# -lt 2 ]] && { echo "Error: --cache-dir requires a path"; exit 1; }
      CACHE_DIR="$2"
      shift 2
      ;;
    --cache-dir=*)
      CACHE_DIR="${1#*=}"
      shift
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -gt 2 ]]; then
  echo "Usage: ./install.sh [rocm|cuda] [env_dir] [--hpc] [--cache-dir <dir>]"
  exit 1
fi

BACKEND="${POSITIONAL[0]:-cuda}"
export UV_PROJECT_ENVIRONMENT="${POSITIONAL[1]:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
cd "$(dirname "${BASH_SOURCE[0]}")"

command -v uv >/dev/null || { echo "uv not found (pip install uv)"; exit 1; }
case "$BACKEND" in rocm|cuda) ;; *) echo "backend must be rocm or cuda"; exit 1;; esac

# Redirect uv cache away from small $HOME quotas on HPC clusters (e.g. Jean-Zay)
if [[ -z "$CACHE_DIR" && -n "${SCRATCH:-}" ]]; then
  CACHE_DIR="$SCRATCH/.cache/uv"
fi
if [[ -n "$CACHE_DIR" ]]; then
  export UV_CACHE_DIR="$CACHE_DIR"
  export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
fi
if [[ -z "${UV_PYTHON_INSTALL_DIR:-}" ]]; then
  if [[ -n "${WORK:-}" ]]; then
    export UV_PYTHON_INSTALL_DIR="$WORK/.local/share/uv/python"
  elif [[ -n "$CACHE_DIR" ]]; then
    export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
  fi
fi

# Force uv's standalone Python (includes Python.h) instead of minimal OS /usr/bin/python3.11
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"

EXTRAS=(--extra "$BACKEND")
[[ "$HPC" == "1" ]] && EXTRAS+=(--extra hpc)

echo ">> uv sync (python $PYTHON_VERSION, extras: ${EXTRAS[*]}, cache: ${UV_CACHE_DIR:-default})"
uv sync --python "$PYTHON_VERSION" "${EXTRAS[@]}"

echo ">> Sanity check"
HPC="$HPC" "$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
import os, sysconfig, torch, transformers, peft, trl, datasets, bitsandbytes

inc_dir = sysconfig.get_path("include")
assert inc_dir and os.path.isfile(os.path.join(inc_dir, "Python.h")), (
    f"Python.h not found in {inc_dir} (required by Triton JIT compilation)"
)

print("python headers:", inc_dir)
print("torch", torch.__version__, "| hip", torch.version.hip, "| cuda", torch.version.cuda,
      "| gpu available:", torch.cuda.is_available())
from importlib.metadata import version as v
print("transformers", v("transformers"), "| datasets", v("datasets"),
      "| trl", v("trl"), "| peft", v("peft"), "| bitsandbytes", v("bitsandbytes"))
if os.environ.get("HPC") == "1":
    import nbconvert
    print("nbconvert", v("nbconvert"))
PY
echo ">> Done. source $UV_PROJECT_ENVIRONMENT/bin/activate"
