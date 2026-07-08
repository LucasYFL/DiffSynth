#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

ENV_PREFIX="${ENV_PREFIX:-${REPO_ROOT}/.conda/envs/diffsynth-biolab-wan}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/biolab_wan_lora}"
DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata_train.csv"
if [[ ! -f "${DEFAULT_METADATA_PATH}" ]]; then
  DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata.csv"
fi
METADATA_PATH="${METADATA_PATH:-${DEFAULT_METADATA_PATH}}"
MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-TI2V-5B}"
OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/models/train/biolab_wan22_ti2v_5b_lora}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_single_gpu.yaml}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
SAVE_STEPS="${SAVE_STEPS:-}"
LORA_ALPHA="${LORA_ALPHA:-}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
EXTRA_INPUTS="${EXTRA_INPUTS:-input_image}"

case ",${EXTRA_INPUTS}," in
  *,input_image,*) ;;
  *)
    echo "BioLab Wan2.2 training requires first-frame conditioning: EXTRA_INPUTS must include input_image." >&2
    exit 1
    ;;
esac

if [[ ! -f "${METADATA_PATH}" ]]; then
  echo "Missing metadata: ${METADATA_PATH}" >&2
  echo "Run prepare_biolab_wan_dataset.py first." >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${ENV_PREFIX}"
fi

export DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM=false

MODEL_CONFIGS="${MODEL_ID}:diffusion_pytorch_model*.safetensors,${MODEL_ID}:models_t5_umt5-xxl-enc-bf16.pth,${MODEL_ID}:Wan2.2_VAE.pth"
TRAIN_ARGS=()
if [[ -n "${SAVE_STEPS}" ]]; then
  TRAIN_ARGS+=(--save_steps "${SAVE_STEPS}")
fi
if [[ -n "${LORA_ALPHA}" ]]; then
  TRAIN_ARGS+=(--lora_alpha "${LORA_ALPHA}")
fi

accelerate launch --config_file "${ACCELERATE_CONFIG}" examples/wanvideo/model_training/train.py \
  --dataset_base_path "${DATASET_ROOT}" \
  --dataset_metadata_path "${METADATA_PATH}" \
  --data_file_keys "video" \
  --height "${HEIGHT:-480}" \
  --width "${WIDTH:-832}" \
  --num_frames "${NUM_FRAMES:-49}" \
  --dataset_repeat "${DATASET_REPEAT:-100}" \
  --model_id_with_origin_paths "${MODEL_CONFIGS}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --num_epochs "${NUM_EPOCHS:-5}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --dataset_num_workers "${DATASET_NUM_WORKERS}" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${OUTPUT_PATH}" \
  --lora_base_model "dit" \
  --lora_target_modules "${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}" \
  --lora_rank "${LORA_RANK:-32}" \
  --lora_dropout "${LORA_DROPOUT}" \
  "${TRAIN_ARGS[@]}" \
  "$@" \
  --extra_inputs "${EXTRA_INPUTS}" \
  --no_redirect_common_files \
  --use_gradient_checkpointing
