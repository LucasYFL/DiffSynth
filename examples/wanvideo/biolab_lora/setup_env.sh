#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-${REPO_ROOT}/.conda/envs/diffsynth-biolab-wan}"
CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${REPO_ROOT}/.conda/pkgs}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"

mkdir -p "${CONDA_PKGS_DIRS}"
mkdir -p "${XDG_CACHE_HOME}"
export CONDA_PKGS_DIRS
export XDG_CACHE_HOME
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found on PATH. Source your conda init script first." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if [[ ! -d "${ENV_PREFIX}" ]]; then
  conda create -y -p "${ENV_PREFIX}" python=3.10
fi

conda activate "${ENV_PREFIX}"
python -m pip install --upgrade pip

# Install CUDA PyTorch before the editable DiffSynth install. Override this
# command by setting SKIP_TORCH_INSTALL=1 if your cluster image already provides
# a compatible torch build in this environment.
if [[ "${SKIP_TORCH_INSTALL:-0}" != "1" ]]; then
  python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
fi

python -m pip install -e "${REPO_ROOT}"
python -m pip install pyarrow

python - <<'PY'
import importlib.metadata as m
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("diffsynth", m.version("diffsynth"))
print("pyarrow", m.version("pyarrow"))
PY

echo "Environment ready: ${ENV_PREFIX}"
