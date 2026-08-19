#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
WAN_MODEL_ID="${WAN_MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
TOKENIZER_MODEL_ID="${TOKENIZER_MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

biolab_activate_env

if [[ -x "${ENV_PREFIX}/bin/hf" || -x "${ENV_PREFIX}/bin/huggingface-cli" ]]; then
  export PATH="${ENV_PREFIX}/bin:${PATH}"
fi

if command -v hf >/dev/null 2>&1; then
  HF_DOWNLOAD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_DOWNLOAD=(huggingface-cli download)
else
  echo "Neither hf nor huggingface-cli was found. Run setup_env.sh first." >&2
  exit 1
fi

mkdir -p "${MODEL_BASE}"

echo "BioLab profile: ${BIOLAB_SERVER_PROFILE}; env manager: ${BIOLAB_ENV_MANAGER}; model base: ${MODEL_BASE}"
echo "Downloading ${WAN_MODEL_ID} to ${MODEL_BASE}/${WAN_MODEL_ID}"
"${HF_DOWNLOAD[@]}" "${WAN_MODEL_ID}"   --include "high_noise_model/diffusion_pytorch_model*.safetensors"   --include "low_noise_model/diffusion_pytorch_model*.safetensors"   --include "models_t5_umt5-xxl-enc-bf16.pth"   --include "Wan2.1_VAE.pth"   --local-dir "${MODEL_BASE}/${WAN_MODEL_ID}"

echo "Downloading tokenizer files to ${MODEL_BASE}/${TOKENIZER_MODEL_ID}"
"${HF_DOWNLOAD[@]}" "${TOKENIZER_MODEL_ID}"   --include "google/umt5-xxl/*"   --local-dir "${MODEL_BASE}/${TOKENIZER_MODEL_ID}"

echo "A14B I2V model files are staged for offline training under ${MODEL_BASE}"
