#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

export BIOLAB_ENV_MANAGER="${BIOLAB_ENV_MANAGER:-uv}"
export ENV_PREFIX="${ENV_PREFIX:-${REPO_ROOT}/.venv-biolab-wan}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"

if [[ "${BIOLAB_ENV_MANAGER}" != "uv" ]]; then
  echo "This comparison launcher is pinned to uv. Set BIOLAB_ENV_MANAGER=uv or run the Python script manually." >&2
  exit 1
fi
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  echo "Missing uv environment at ${ENV_PREFIX}; run examples/wanvideo/biolab_lora/setup_env.sh first." >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv was not found on PATH." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${ENV_PREFIX}/bin/activate"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

exec uv run --active --no-sync --offline python examples/wanvideo/biolab_lora/generate_test_comparison.py "$@"
