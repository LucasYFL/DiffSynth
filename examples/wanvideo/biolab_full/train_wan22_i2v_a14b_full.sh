#!/usr/bin/env bash
set -euo pipefail

# Generic six-GPU full-weight Wan2.2 I2V-A14B launcher for BioLab.
# This is deliberately separate from every LoRA launcher.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

require_boolean() {
  local name="$1"
  local value="${!name}"
  if [[ "${value}" != "0" && "${value}" != "1" ]]; then
    die "${name} must be 0 or 1; got ${value}."
  fi
}

require_positive_integer() {
  local name="$1"
  local value="${!name}"
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    die "${name} must be a positive integer; got ${value}."
  fi
}

DRY_RUN="${DRY_RUN:-0}"
FULL_MEMORY_PROFILE="${FULL_MEMORY_PROFILE:-zero3}"
FP8_FROZEN_MODELS="${FP8_FROZEN_MODELS:-0}"
ALLOW_UNVERIFIED_FP8_WITH_ZERO3="${ALLOW_UNVERIFIED_FP8_WITH_ZERO3:-0}"
INITIALIZE_MODEL_ON_CPU="${INITIALIZE_MODEL_ON_CPU:-1}"
ENABLE_CSV_LOG="${ENABLE_CSV_LOG:-1}"
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"
FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING:-0}"
DISABLE_INLINE_VALIDATION="${DISABLE_INLINE_VALIDATION:-0}"
DISABLE_MODEL_SAVE="${DISABLE_MODEL_SAVE:-0}"
FAIL_ON_NONFINITE_LOSS="${FAIL_ON_NONFINITE_LOSS:-1}"
TRUE_CONSTANT_LR="${TRUE_CONSTANT_LR:-1}"

for boolean_name in \
  DRY_RUN FP8_FROZEN_MODELS ALLOW_UNVERIFIED_FP8_WITH_ZERO3 \
  INITIALIZE_MODEL_ON_CPU ENABLE_CSV_LOG ENABLE_TENSORBOARD_LOG \
  ENABLE_SWANLAB_LOG ENABLE_WANDB_LOG FRAME_BUCKETED_SAMPLING \
  DISABLE_INLINE_VALIDATION DISABLE_MODEL_SAVE FAIL_ON_NONFINITE_LOSS \
  TRUE_CONSTANT_LR; do
  require_boolean "${boolean_name}"
done

case "${FULL_MEMORY_PROFILE}" in
  zero2)
    DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_full/accelerate_config_zero2_6gpu.yaml"
    ;;
  zero2_cpu_offload)
    DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_full/accelerate_config_zero2_cpu_offload_6gpu.yaml"
    ;;
  zero3)
    DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_full/accelerate_config_zero3_6gpu.yaml"
    ;;
  zero3_cpu_offload)
    DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_full/accelerate_config_zero3_cpu_offload_6gpu.yaml"
    ;;
  *)
    die "FULL_MEMORY_PROFILE must be zero2, zero2_cpu_offload, zero3, or zero3_cpu_offload; got ${FULL_MEMORY_PROFILE}."
    ;;
esac
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${DEFAULT_ACCELERATE_CONFIG}}"
CONFIG_VALIDATOR="${REPO_ROOT}/examples/wanvideo/biolab_full/validate_deepspeed_config.py"

if [[ "${INITIALIZE_MODEL_ON_CPU}" != "1" ]]; then
  die "Full-weight ZeRO training requires INITIALIZE_MODEL_ON_CPU=1."
fi
if [[ -n "${SAVE_TRAINING_STATE_STEPS:-}" || -n "${RESUME_TRAINING_STATE:-}" ]]; then
  die "The current complete-state format is LoRA-specific and is disabled for full-weight ZeRO training."
fi
if [[ "${SAVE_TRAINING_STATE:-0}" != "0" ]]; then
  die "SAVE_TRAINING_STATE is disabled until native sharded ZeRO save/resume is implemented and tested."
fi

for raw_arg in "$@"; do
  case "${raw_arg}" in
    --lora_*|--preset_lora_*|--trainable_models|--trainable_models=*|\
    --fp8_models|--fp8_models=*|--resume_from_checkpoint|\
    --resume_from_checkpoint=*|--save_training_state|\
    --save_training_state_steps|--save_training_state_steps=*|\
    --resume_training_state|--resume_training_state=*)
      die "Argument ${raw_arg} is controlled or forbidden by the full-weight launcher."
      ;;
  esac
done

DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/biolab_wan_full}"
DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata_train.csv"
[[ -f "${DEFAULT_METADATA_PATH}" ]] || DEFAULT_METADATA_PATH="${DATASET_ROOT}/metadata.csv"
METADATA_PATH="${METADATA_PATH:-${DEFAULT_METADATA_PATH}}"
DEFAULT_VALIDATION_METADATA_PATH="${DATASET_ROOT}/metadata_test.csv"
if [[ -f "${DEFAULT_VALIDATION_METADATA_PATH}" ]]; then
  VALIDATION_METADATA_PATH="${VALIDATION_METADATA_PATH:-${DEFAULT_VALIDATION_METADATA_PATH}}"
else
  VALIDATION_METADATA_PATH="${VALIDATION_METADATA_PATH:-}"
fi

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
MODEL_DIR="${MODEL_BASE}/${MODEL_ID}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_DIR}/google/umt5-xxl}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
OUTPUT_PROFILE="${FULL_MEMORY_PROFILE}_bf16"
if [[ "${FP8_FROZEN_MODELS}" == "1" ]]; then
  OUTPUT_PROFILE="${OUTPUT_PROFILE}_fp8_frozen_t5_vae"
fi

case "${WAN_NOISE_STAGE}" in
  high|high_noise)
    WAN_NOISE_STAGE="high"
    DIFFUSION_PATTERN="high_noise_model/diffusion_pytorch_model*.safetensors"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-0.358}"
    DEFAULT_OUTPUT_PATH="${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_high_noise_full_${OUTPUT_PROFILE}"
    ;;
  low|low_noise)
    WAN_NOISE_STAGE="low"
    DIFFUSION_PATTERN="low_noise_model/diffusion_pytorch_model*.safetensors"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0.358}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-1}"
    DEFAULT_OUTPUT_PATH="${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_low_noise_full_${OUTPUT_PROFILE}"
    ;;
  *)
    die "WAN_NOISE_STAGE must be high or low; got ${WAN_NOISE_STAGE}."
    ;;
esac
OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT_PATH}}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
if [[ ! "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+){5}$ ]]; then
  die "This launcher requires exactly six comma-separated GPU IDs; got ${CUDA_VISIBLE_DEVICES}."
fi
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
declare -A SEEN_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  [[ -z "${SEEN_GPU_IDS[${gpu_id}]:-}" ]] \
    || die "CUDA_VISIBLE_DEVICES contains duplicate GPU ID ${gpu_id}."
  SEEN_GPU_IDS["${gpu_id}"]=1
done
export CUDA_VISIBLE_DEVICES

GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-}"
if [[ "${FULL_MEMORY_PROFILE}" == zero2* ]]; then
  DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL=500000000
else
  DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL=""
fi
OPTIMIZER_PARAM_GROUP_MAX_NUMEL="${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-${DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL}}"
MAX_PIXELS="${MAX_PIXELS:-1048576}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
TRAIN_SEED="${TRAIN_SEED:-0}"
DATA_SEED="${DATA_SEED:-${TRAIN_SEED}}"
SAVE_STEPS="${SAVE_STEPS:-1000000}"
VALIDATION_STEPS="${VALIDATION_STEPS:-0}"
VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
DATASET_REPEAT="${DATASET_REPEAT:-1}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-49}"
EXTRA_INPUTS="${EXTRA_INPUTS:-input_image}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

for positive_name in \
  GRADIENT_ACCUMULATION_STEPS BATCH_SIZE SAVE_STEPS NUM_EPOCHS \
  DATASET_REPEAT NUM_FRAMES; do
  require_positive_integer "${positive_name}"
done
if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
  require_positive_integer MAX_TRAIN_STEPS
fi
if [[ -n "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}" ]]; then
  require_positive_integer OPTIMIZER_PARAM_GROUP_MAX_NUMEL
fi
if [[ ! "${VALIDATION_STEPS}" =~ ^[0-9]+$ ]]; then
  die "VALIDATION_STEPS must be a non-negative integer; got ${VALIDATION_STEPS}."
fi
case ",${EXTRA_INPUTS}," in
  *,input_image,*) ;;
  *) die "I2V full training requires EXTRA_INPUTS to include input_image." ;;
esac

[[ -d "${DATASET_ROOT}" ]] || die "Missing dataset root: ${DATASET_ROOT}"
[[ -s "${METADATA_PATH}" ]] || die "Missing or empty training metadata: ${METADATA_PATH}"
if [[ "${DISABLE_INLINE_VALIDATION}" != "1" && -n "${VALIDATION_METADATA_PATH}" ]]; then
  [[ -s "${VALIDATION_METADATA_PATH}" ]] \
    || die "Missing or empty validation metadata: ${VALIDATION_METADATA_PATH}"
fi
[[ -d "${MODEL_DIR}" ]] || die "Missing staged Wan model directory: ${MODEL_DIR}"
[[ -d "${TOKENIZER_PATH}" ]] || die "Missing staged Wan tokenizer: ${TOKENIZER_PATH}"
[[ -f "${MODEL_DIR}/models_t5_umt5-xxl-enc-bf16.pth" ]] \
  || die "Missing staged T5 weights under ${MODEL_DIR}."
[[ -f "${MODEL_DIR}/Wan2.1_VAE.pth" ]] \
  || die "Missing staged VAE weights under ${MODEL_DIR}."
compgen -G "${MODEL_DIR}/${DIFFUSION_PATTERN}" >/dev/null \
  || die "Missing staged ${WAN_NOISE_STAGE}-noise diffusion shards under ${MODEL_DIR}."
[[ -f "${ACCELERATE_CONFIG}" ]] || die "Missing Accelerate config: ${ACCELERATE_CONFIG}"
[[ -f "${CONFIG_VALIDATOR}" ]] || die "Missing DeepSpeed config validator: ${CONFIG_VALIDATOR}"
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  [[ -s "${RESUME_FROM_CHECKPOINT}" ]] \
    || die "Missing weights-only warm-start checkpoint: ${RESUME_FROM_CHECKPOINT}"
fi

OUTPUT_PATH="$(realpath -m "${OUTPUT_PATH}")"
DATASET_ROOT="$(realpath -e "${DATASET_ROOT}")"
[[ "${OUTPUT_PATH}" != "${REPO_ROOT}" && "${OUTPUT_PATH}" != "${DATASET_ROOT}" ]] \
  || die "OUTPUT_PATH must not equal the repository or dataset root."

biolab_activate_env
"${BIOLAB_PYTHON}" "${CONFIG_VALIDATOR}" \
  --accelerate-config "${ACCELERATE_CONFIG}" \
  --profile "${FULL_MEMORY_PROFILE}" \
  --expected-processes 6

export DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED="${TRAIN_SEED}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${REPO_ROOT}/outputs/full_finetune_runtime_cache/torch_extensions_py310_t260_cu124_ds0193}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/outputs/full_finetune_runtime_cache/triton_py310_t260_cu124}"
if [[ "${BIOLAB_SERVER_PROFILE}" == "runpod" ]]; then
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
fi

DIFFUSION_SPEC="${MODEL_ID}:${DIFFUSION_PATTERN}"
T5_SPEC="${MODEL_ID}:models_t5_umt5-xxl-enc-bf16.pth"
VAE_SPEC="${MODEL_ID}:Wan2.1_VAE.pth"
MODEL_CONFIGS="${DIFFUSION_SPEC},${T5_SPEC},${VAE_SPEC}"

TRAIN_ARGS=(
  --tokenizer_path "${TOKENIZER_PATH}"
  --seed "${TRAIN_SEED}"
  --data_seed "${DATA_SEED}"
  --save_steps "${SAVE_STEPS}"
  --use_gradient_checkpointing
  --initialize_model_on_cpu
  --strict_resume_from_checkpoint
)
if [[ "${FRAME_BUCKETED_SAMPLING}" == "1" ]]; then
  TRAIN_ARGS+=(--frame_bucketed_sampling)
fi
if [[ "${FAIL_ON_NONFINITE_LOSS}" == "1" ]]; then
  TRAIN_ARGS+=(--fail_on_nonfinite_loss)
fi
if [[ "${TRUE_CONSTANT_LR}" == "1" ]]; then
  TRAIN_ARGS+=(--true_constant_lr)
fi
if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
  TRAIN_ARGS+=(--max_train_steps "${MAX_TRAIN_STEPS}")
fi
if [[ -n "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}" ]]; then
  TRAIN_ARGS+=(--optimizer_param_group_max_numel "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}")
fi
if [[ "${DISABLE_INLINE_VALIDATION}" == "1" ]]; then
  TRAIN_ARGS+=(--disable_inline_validation)
elif [[ -n "${VALIDATION_METADATA_PATH}" ]]; then
  TRAIN_ARGS+=(
    --validation_dataset_metadata_path "${VALIDATION_METADATA_PATH}"
    --validation_steps "${VALIDATION_STEPS}"
    --validation_num_batches "${VALIDATION_NUM_BATCHES}"
  )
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
if [[ "${DISABLE_MODEL_SAVE}" == "1" ]]; then
  TRAIN_ARGS+=(--disable_model_save)
fi
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  TRAIN_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [[ "${FP8_FROZEN_MODELS}" == "1" ]]; then
  if [[ "${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" != "1" ]]; then
    die "Frozen-model FP8 with ZeRO-3 is unverified; set ALLOW_UNVERIFIED_FP8_WITH_ZERO3=1 only for a monitored probe."
  fi
  TRAIN_ARGS+=(--fp8_models "${T5_SPEC},${VAE_SPEC}")
  printf 'WARNING: experimental FP8 storage is enabled only for frozen T5/VAE; the trainable DiT remains BF16.\n' >&2
fi

CMD=(
  accelerate launch --config_file "${ACCELERATE_CONFIG}"
  examples/wanvideo/model_training/train.py
  --dataset_base_path "${DATASET_ROOT}"
  --dataset_metadata_path "${METADATA_PATH}"
  --data_file_keys video
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --max_pixels "${MAX_PIXELS}"
  --num_frames "${NUM_FRAMES}"
  --dataset_repeat "${DATASET_REPEAT}"
  --model_id_with_origin_paths "${MODEL_CONFIGS}"
  --learning_rate "${LEARNING_RATE}"
  --weight_decay "${WEIGHT_DECAY}"
  --batch_size "${BATCH_SIZE}"
  --num_epochs "${NUM_EPOCHS}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --dataset_num_workers "${DATASET_NUM_WORKERS}"
  --remove_prefix_in_ckpt pipe.dit.
  --output_path "${OUTPUT_PATH}"
  --trainable_models dit
  --max_timestep_boundary "${MAX_TIMESTEP_BOUNDARY}"
  --min_timestep_boundary "${MIN_TIMESTEP_BOUNDARY}"
  "${TRAIN_ARGS[@]}"
  "$@"
  --extra_inputs "${EXTRA_INPUTS}"
  --no_redirect_common_files
)

printf '%s\n' \
  "mode=full_weight" \
  "trainable_precision=bf16" \
  "trainable_model=dit" \
  "noise_stage=${WAN_NOISE_STAGE}" \
  "memory_profile=${FULL_MEMORY_PROFILE}" \
  "learning_rate=${LEARNING_RATE}" \
  "scheduler=$([[ ${TRUE_CONSTANT_LR} == 1 ]] && printf true_constant || printf legacy_constantlr)" \
  "fail_on_nonfinite_loss=${FAIL_ON_NONFINITE_LOSS}" \
  "max_train_steps=${MAX_TRAIN_STEPS:-none}" \
  "optimizer_param_group_max_numel=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}" \
  "frozen_t5_vae_fp8=${FP8_FROZEN_MODELS}" \
  "gpus=${CUDA_VISIBLE_DEVICES}" \
  "dataset=${DATASET_ROOT}" \
  "metadata=${METADATA_PATH}" \
  "validation=${VALIDATION_METADATA_PATH:-none}" \
  "weights_only_warm_start=${RESUME_FROM_CHECKPOINT:-none}" \
  "output=${OUTPUT_PATH}"

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'command='
  printf '%q ' "${CMD[@]}"
  printf '\ndry_run=complete; no training or output-directory mutation was performed.\n'
  exit 0
fi

if ! "${BIOLAB_PYTHON}" -c 'import deepspeed' >/dev/null 2>&1; then
  die "DeepSpeed is not installed in ${ENV_PREFIX}. Install it explicitly, then rerun the config validator and a two-step probe."
fi

exec "${CMD[@]}"
