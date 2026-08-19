#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"

PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${REPO_ROOT}/.conda/pkgs}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${REPO_ROOT}/.cache/uv}"
HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"

mkdir -p "${CONDA_PKGS_DIRS}"
mkdir -p "${XDG_CACHE_HOME}"
mkdir -p "${UV_CACHE_DIR}"
mkdir -p "${HF_HOME}"
export CONDA_PKGS_DIRS
export XDG_CACHE_HOME
export UV_CACHE_DIR
export HF_HOME
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

echo "BioLab profile: ${BIOLAB_SERVER_PROFILE}; env manager: ${BIOLAB_ENV_MANAGER}; env: ${ENV_PREFIX}"

case "${BIOLAB_ENV_MANAGER}" in
  uv)
    if ! command -v uv >/dev/null 2>&1; then
      echo "uv was not found on PATH. Install uv or set BIOLAB_ENV_MANAGER=conda." >&2
      exit 1
    fi
    uv venv --python "${PYTHON_VERSION}" "${ENV_PREFIX}"
    PYTHON_BIN="${ENV_PREFIX}/bin/python"
    uv pip install --python "${PYTHON_BIN}" --upgrade pip
    if [[ "${SKIP_TORCH_INSTALL:-0}" != "1" ]]; then
      uv pip install --python "${PYTHON_BIN}" torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
    fi
    uv pip install --python "${PYTHON_BIN}" -e "${REPO_ROOT}" pyarrow "huggingface_hub[cli]"
    ;;
  conda)
    if ! command -v conda >/dev/null 2>&1; then
      echo "conda was not found on PATH. Source your conda init script first." >&2
      exit 1
    fi
    eval "$(conda shell.bash hook)"
    if [[ ! -d "${ENV_PREFIX}" ]]; then
      conda create -y -p "${ENV_PREFIX}" "python=${PYTHON_VERSION}"
    fi
    conda activate "${ENV_PREFIX}"
    python -m pip install --upgrade pip
    if [[ "${SKIP_TORCH_INSTALL:-0}" != "1" ]]; then
      python -m pip install torch torchvision --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
    fi
    python -m pip install -e "${REPO_ROOT}"
    python -m pip install pyarrow "huggingface_hub[cli]"
    PYTHON_BIN="$(command -v python)"
    ;;
  *)
    echo "Unsupported BIOLAB_ENV_MANAGER=${BIOLAB_ENV_MANAGER}; expected uv or conda." >&2
    exit 1
    ;;
esac

"${PYTHON_BIN}" - <<'VERIFY'
import importlib.metadata as m
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("diffsynth", m.version("diffsynth"))
print("pyarrow", m.version("pyarrow"))
print("huggingface_hub", m.version("huggingface-hub"))
VERIFY

echo "Environment ready: ${ENV_PREFIX}"
