#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_export_runpod_cuda_default

DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/biolab_wan_lora}"
DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata_train.csv"
if [[ ! -f "${DEFAULT_METADATA_PATH}" ]]; then
  DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata.csv"
fi
METADATA_PATH="${METADATA_PATH:-${DEFAULT_METADATA_PATH}}"
DEFAULT_VALIDATION_METADATA_PATH="${DATASET_ROOT}/metadata_test.csv"
if [[ -f "${DEFAULT_VALIDATION_METADATA_PATH}" ]]; then
  VALIDATION_METADATA_PATH="${VALIDATION_METADATA_PATH:-${DEFAULT_VALIDATION_METADATA_PATH}}"
else
  VALIDATION_METADATA_PATH="${VALIDATION_METADATA_PATH:-}"
fi
MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-TI2V-5B}"
OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/models/train/biolab_wan22_ti2v_5b_lora}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_single_gpu.yaml}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
SAVE_STEPS="${SAVE_STEPS:-}"
VALIDATION_STEPS="${VALIDATION_STEPS:-${SAVE_STEPS}}"
VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES:-8}"
ENABLE_CSV_LOG="${ENABLE_CSV_LOG:-1}"
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"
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
if [[ -n "${VALIDATION_METADATA_PATH}" && ! -f "${VALIDATION_METADATA_PATH}" ]]; then
  echo "Missing validation metadata: ${VALIDATION_METADATA_PATH}" >&2
  exit 1
fi

biolab_activate_env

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
if [[ -n "${VALIDATION_METADATA_PATH}" ]]; then
  TRAIN_ARGS+=(--validation_dataset_metadata_path "${VALIDATION_METADATA_PATH}" --validation_num_batches "${VALIDATION_NUM_BATCHES}")
  if [[ -n "${VALIDATION_STEPS}" && "${VALIDATION_STEPS}" != "0" ]]; then
    TRAIN_ARGS+=(--validation_steps "${VALIDATION_STEPS}")
  fi
fi
if [[ "${ENABLE_CSV_LOG}" == "1" ]]; then
  TRAIN_ARGS+=(--enable_csv_log)
fi
if [[ "${ENABLE_TENSORBOARD_LOG}" == "1" ]]; then
  TRAIN_ARGS+=(--enable_tensorboard_log)
fi
if [[ "${ENABLE_SWANLAB_LOG}" == "1" ]]; then
  TRAIN_ARGS+=(--enable_swanlab_log)
fi
if [[ "${ENABLE_WANDB_LOG}" == "1" ]]; then
  TRAIN_ARGS+=(--enable_wandb_log)
fi

echo "BioLab profile: ${BIOLAB_SERVER_PROFILE}; env manager: ${BIOLAB_ENV_MANAGER}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}; validation=${VALIDATION_METADATA_PATH:-none}; csv_log=${ENABLE_CSV_LOG}"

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
