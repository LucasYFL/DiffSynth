#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-${REPO_ROOT}/.conda/envs/diffsynth-biolab-wan}"
MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
WAN_MODEL_ID="${WAN_MODEL_ID:-Wan-AI/Wan2.2-TI2V-5B}"
TOKENIZER_MODEL_ID="${TOKENIZER_MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [[ -x "${ENV_PREFIX}/bin/hf" || -x "${ENV_PREFIX}/bin/huggingface-cli" ]]; then
  export PATH="${ENV_PREFIX}/bin:${PATH}"
fi

if command -v hf >/dev/null 2>&1; then
  HF_DOWNLOAD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_DOWNLOAD=(huggingface-cli download)
else
  echo "Neither hf nor huggingface-cli was found. Activate the DiffSynth environment first." >&2
  exit 1
fi

mkdir -p "${MODEL_BASE}"

echo "Downloading ${WAN_MODEL_ID} to ${MODEL_BASE}/${WAN_MODEL_ID}"
"${HF_DOWNLOAD[@]}" "${WAN_MODEL_ID}" \
  --include "diffusion_pytorch_model*.safetensors" \
  --include "models_t5_umt5-xxl-enc-bf16.pth" \
  --include "Wan2.2_VAE.pth" \
  --local-dir "${MODEL_BASE}/${WAN_MODEL_ID}"

echo "Downloading tokenizer files to ${MODEL_BASE}/${TOKENIZER_MODEL_ID}"
"${HF_DOWNLOAD[@]}" "${TOKENIZER_MODEL_ID}" \
  --include "google/umt5-xxl/*" \
  --local-dir "${MODEL_BASE}/${TOKENIZER_MODEL_ID}"

echo "Model files are staged for offline training under ${MODEL_BASE}"
