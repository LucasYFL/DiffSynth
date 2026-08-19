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
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_single_gpu.yaml}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_PIXELS="${MAX_PIXELS:-1048576}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
TRAIN_SEED="${TRAIN_SEED:-0}"
DATA_SEED="${DATA_SEED:-${TRAIN_SEED}}"
FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING:-0}"
DISABLE_INLINE_VALIDATION="${DISABLE_INLINE_VALIDATION:-0}"
SAVE_STEPS="${SAVE_STEPS:-}"
SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS:-}"
VALIDATION_STEPS="${VALIDATION_STEPS:-${SAVE_STEPS}}"
VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES:-8}"
ENABLE_CSV_LOG="${ENABLE_CSV_LOG:-1}"
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"
SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE:-0}"
RESUME_TRAINING_STATE="${RESUME_TRAINING_STATE:-}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-1}"
USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-0}"
GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-}"
LORA_ALPHA="${LORA_ALPHA:-}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
EXTRA_INPUTS="${EXTRA_INPUTS:-input_image}"
DEFAULT_TOKENIZER_PATH="${MODEL_BASE}/${MODEL_ID}/google/umt5-xxl"
if [[ ! -d "${DEFAULT_TOKENIZER_PATH}" ]]; then
  DEFAULT_TOKENIZER_PATH="${MODEL_BASE}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
fi
TOKENIZER_PATH="${TOKENIZER_PATH:-${DEFAULT_TOKENIZER_PATH}}"

case "${WAN_NOISE_STAGE}" in
  high|high_noise)
    WAN_NOISE_STAGE="high"
    DIFFUSION_PATTERN="high_noise_model/diffusion_pytorch_model*.safetensors"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-0.358}"
    DEFAULT_OUTPUT_PATH="${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_high_noise_lora"
    ;;
  low|low_noise)
    WAN_NOISE_STAGE="low"
    DIFFUSION_PATTERN="low_noise_model/diffusion_pytorch_model*.safetensors"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0.358}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-1}"
    DEFAULT_OUTPUT_PATH="${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_low_noise_lora"
    ;;
  *)
    echo "WAN_NOISE_STAGE must be high or low, got: ${WAN_NOISE_STAGE}" >&2
    exit 1
    ;;
esac
OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT_PATH}}"

for boolean_name in \
  FRAME_BUCKETED_SAMPLING DISABLE_INLINE_VALIDATION ENABLE_CSV_LOG \
  ENABLE_TENSORBOARD_LOG ENABLE_SWANLAB_LOG ENABLE_WANDB_LOG \
  SAVE_TRAINING_STATE USE_GRADIENT_CHECKPOINTING \
  USE_GRADIENT_CHECKPOINTING_OFFLOAD; do
  boolean_value="${!boolean_name}"
  if [[ "${boolean_value}" != "0" && "${boolean_value}" != "1" ]]; then
    printf '%s must be 0 or 1; got %s.\n' \
      "${boolean_name}" "${boolean_value}" >&2
    exit 2
  fi
done
for positive_name in SAVE_STEPS SAVE_TRAINING_STATE_STEPS; do
  positive_value="${!positive_name}"
  if [[ -n "${positive_value}" && ! "${positive_value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer when set; got %s.\n' \
      "${positive_name}" "${positive_value}" >&2
    exit 2
  fi
done
if [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" == "1" && "${USE_GRADIENT_CHECKPOINTING}" != "1" ]]; then
  printf 'Activation-checkpoint CPU offload requires USE_GRADIENT_CHECKPOINTING=1.\n' >&2
  exit 2
fi
if [[ -n "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" ]]; then
  if [[ ! "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES must be a positive integer; got %s.\n' \
      "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" >&2
    exit 2
  fi
  if [[ "${USE_GRADIENT_CHECKPOINTING}" != "1" || "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" != "1" ]]; then
    printf 'GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES requires gradient checkpointing and activation-checkpoint CPU offload.\n' >&2
    exit 2
  fi
fi
if [[ ! -f "${ACCELERATE_CONFIG}" ]]; then
  printf 'Missing accelerate config: %s\n' "${ACCELERATE_CONFIG}" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  if [[ ! "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    printf 'CUDA_VISIBLE_DEVICES must be a comma-separated list of GPU indices; got %s.\n' \
      "${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
  fi
  declare -A SEEN_GPU_IDS=()
  IFS=',' read -r -a GENERIC_GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
  for gpu_id in "${GENERIC_GPU_IDS[@]}"; do
    if [[ -n "${SEEN_GPU_IDS[${gpu_id}]:-}" ]]; then
      printf 'CUDA_VISIBLE_DEVICES contains duplicate GPU ID %s.\n' "${gpu_id}" >&2
      exit 2
    fi
    SEEN_GPU_IDS["${gpu_id}"]=1
  done
fi

case ",${EXTRA_INPUTS}," in
  *,input_image,*) ;;
  *)
    echo "BioLab Wan2.2 I2V-A14B training requires first-frame conditioning: EXTRA_INPUTS must include input_image." >&2
    exit 1
    ;;
esac

if [[ ! -f "${METADATA_PATH}" ]]; then
  echo "Missing metadata: ${METADATA_PATH}" >&2
  echo "Run prepare_biolab_wan_dataset.py first." >&2
  exit 1
fi
if [[ "${DISABLE_INLINE_VALIDATION}" != "1" && -n "${VALIDATION_METADATA_PATH}" && ! -f "${VALIDATION_METADATA_PATH}" ]]; then
  echo "Missing validation metadata: ${VALIDATION_METADATA_PATH}" >&2
  exit 1
fi

if [[ ! -d "${TOKENIZER_PATH}" ]]; then
  echo "Missing Wan tokenizer directory: ${TOKENIZER_PATH}" >&2
  echo "Set TOKENIZER_PATH or stage google/umt5-xxl under the model directory before offline training." >&2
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
export PYTHONHASHSEED="${TRAIN_SEED}"

MODEL_CONFIGS="${MODEL_ID}:${DIFFUSION_PATTERN},${MODEL_ID}:models_t5_umt5-xxl-enc-bf16.pth,${MODEL_ID}:Wan2.1_VAE.pth"
TRAIN_ARGS=(
  --tokenizer_path "${TOKENIZER_PATH}"
  --seed "${TRAIN_SEED}"
  --data_seed "${DATA_SEED}"
)
if [[ -n "${SAVE_STEPS}" ]]; then
  TRAIN_ARGS+=(--save_steps "${SAVE_STEPS}")
fi
if [[ -n "${LORA_ALPHA}" ]]; then
  TRAIN_ARGS+=(--lora_alpha "${LORA_ALPHA}")
fi
if [[ "${DISABLE_INLINE_VALIDATION}" != "1" && -n "${VALIDATION_METADATA_PATH}" ]]; then
  TRAIN_ARGS+=(--validation_dataset_metadata_path "${VALIDATION_METADATA_PATH}" --validation_num_batches "${VALIDATION_NUM_BATCHES}")
  if [[ -n "${VALIDATION_STEPS}" && "${VALIDATION_STEPS}" != "0" ]]; then
    TRAIN_ARGS+=(--validation_steps "${VALIDATION_STEPS}")
  fi
fi
if [[ "${FRAME_BUCKETED_SAMPLING}" == "1" ]]; then
  TRAIN_ARGS+=(--frame_bucketed_sampling)
fi
if [[ "${DISABLE_INLINE_VALIDATION}" == "1" ]]; then
  TRAIN_ARGS+=(--disable_inline_validation)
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
if [[ "${SAVE_TRAINING_STATE}" == "1" ]]; then
  TRAIN_ARGS+=(--save_training_state)
fi
if [[ -n "${SAVE_TRAINING_STATE_STEPS}" ]]; then
  TRAIN_ARGS+=(--save_training_state_steps "${SAVE_TRAINING_STATE_STEPS}")
fi
if [[ -n "${RESUME_TRAINING_STATE}" ]]; then
  TRAIN_ARGS+=(--resume_training_state "${RESUME_TRAINING_STATE}")
fi
if [[ "${USE_GRADIENT_CHECKPOINTING}" == "1" ]]; then
  TRAIN_ARGS+=(--use_gradient_checkpointing)
else
  TRAIN_ARGS+=(--allow_disable_gradient_checkpointing)
fi
if [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" == "1" ]]; then
  TRAIN_ARGS+=(--use_gradient_checkpointing_offload)
fi
if [[ -n "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" ]]; then
  TRAIN_ARGS+=(
    --gradient_checkpointing_offload_min_frames
    "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}"
  )
fi

if [[ "${BIOLAB_SERVER_PROFILE}" == "runpod" ]]; then
  # The current Runpod H200 container exposes NVLS but NCCL all-reduce fails unless it is disabled.
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
fi

echo "BioLab profile: ${BIOLAB_SERVER_PROFILE}; env manager: ${BIOLAB_ENV_MANAGER}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}; stage=${WAN_NOISE_STAGE}; rank=${LORA_RANK:-64}; tokenizer=${TOKENIZER_PATH}; validation=${VALIDATION_METADATA_PATH:-none}; disable_inline_validation=${DISABLE_INLINE_VALIDATION}; seed=${TRAIN_SEED}; data_seed=${DATA_SEED}; frame_bucketed_sampling=${FRAME_BUCKETED_SAMPLING}; save_training_state_steps=${SAVE_TRAINING_STATE_STEPS:-none}; csv_log=${ENABLE_CSV_LOG}; gradient_checkpointing=${USE_GRADIENT_CHECKPOINTING}; activation_checkpoint_cpu_offload=${USE_GRADIENT_CHECKPOINTING_OFFLOAD}; activation_checkpoint_cpu_offload_min_frames=${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-none}; nccl_nvls=${NCCL_NVLS_ENABLE:-unset}"

accelerate launch --config_file "${ACCELERATE_CONFIG}" \
  examples/wanvideo/model_training/train.py \
  --dataset_base_path "${DATASET_ROOT}" \
  --dataset_metadata_path "${METADATA_PATH}" \
  --data_file_keys "video" \
  --height "${HEIGHT:-480}" \
  --width "${WIDTH:-832}" \
  --max_pixels "${MAX_PIXELS}" \
  --num_frames "${NUM_FRAMES:-49}" \
  --dataset_repeat "${DATASET_REPEAT:-100}" \
  --model_id_with_origin_paths "${MODEL_CONFIGS}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --batch_size "${BATCH_SIZE}" \
  --num_epochs "${NUM_EPOCHS:-5}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --dataset_num_workers "${DATASET_NUM_WORKERS}" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${OUTPUT_PATH}" \
  --lora_base_model "dit" \
  --lora_target_modules "${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}" \
  --lora_rank "${LORA_RANK:-64}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --max_timestep_boundary "${MAX_TIMESTEP_BOUNDARY}" \
  --min_timestep_boundary "${MIN_TIMESTEP_BOUNDARY}" \
  "${TRAIN_ARGS[@]}" \
  "$@" \
  --extra_inputs "${EXTRA_INPUTS}" \
  --no_redirect_common_files
