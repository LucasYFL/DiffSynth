#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
FINALIZER="${REPO_ROOT}/examples/wanvideo/biolab_lora/finalize_finebio_atomic_phase_wan22_step2_v5_dataset.py"
TRAIN="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
DRY_RUN="${DRY_RUN:-0}"

# These values intentionally have no defaults.  The materialized resolution and
# the non-truncating loader ceiling must be chosen explicitly after extraction.
for required_name in DATASET_ROOT WIDTH HEIGHT NUM_FRAMES; do
  if [[ -z "${!required_name:-}" ]]; then
    printf '%s must be set explicitly for the finalized Step-2 v5 dataset.\n' \
      "${required_name}" >&2
    exit 2
  fi
done
for integer_name in WIDTH HEIGHT NUM_FRAMES; do
  integer_value="${!integer_name}"
  if [[ ! "${integer_value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer; got %s.\n' \
      "${integer_name}" "${integer_value}" >&2
    exit 2
  fi
done
if (( WIDTH % 16 != 0 || HEIGHT % 16 != 0 )); then
  printf 'WIDTH and HEIGHT must be multiples of 16; got %sx%s.\n' \
    "${WIDTH}" "${HEIGHT}" >&2
  exit 2
fi
if (( (NUM_FRAMES - 1) % 4 != 0 )); then
  printf 'NUM_FRAMES must satisfy 4n+1; got %s.\n' "${NUM_FRAMES}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  printf 'Missing executable Python environment: %s\n' "${PYTHON}" >&2
  exit 2
fi

BATCH_SIZE="${BATCH_SIZE:-1}"
if [[ "${BATCH_SIZE}" != "1" ]]; then
  printf 'Step-2 v5 variable-length training requires per-process BATCH_SIZE=1.\n' >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
if [[ ! "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  printf 'CUDA_VISIBLE_DEVICES must be a comma-separated list of GPU indices; got %s.\n' \
    "${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
declare -A SEEN_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ -n "${SEEN_GPU_IDS[${gpu_id}]:-}" ]]; then
    printf 'CUDA_VISIBLE_DEVICES contains duplicate GPU ID %s.\n' "${gpu_id}" >&2
    exit 2
  fi
  SEEN_GPU_IDS["${gpu_id}"]=1
done
GPU_COUNT="${#GPU_IDS[@]}"
case "${GPU_COUNT}" in
  6) DEFAULT_GLOBAL_BATCH_SIZE=6; DEFAULT_GRADIENT_ACCUMULATION_STEPS=1 ;;
  5) DEFAULT_GLOBAL_BATCH_SIZE=5; DEFAULT_GRADIENT_ACCUMULATION_STEPS=1 ;;
  3) DEFAULT_GLOBAL_BATCH_SIZE=6; DEFAULT_GRADIENT_ACCUMULATION_STEPS=2 ;;
  *)
    printf 'Use 6 GPUs (global batch 6), 5 GPUs (global batch 5), or 3 GPUs '\
'(global batch 6); got %s GPUs.\n' "${GPU_COUNT}" >&2
    exit 2
    ;;
esac
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${DEFAULT_GLOBAL_BATCH_SIZE}}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-${DEFAULT_GRADIENT_ACCUMULATION_STEPS}}"
for positive_name in GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS; do
  positive_value="${!positive_name}"
  if [[ ! "${positive_value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer; got %s.\n' \
      "${positive_name}" "${positive_value}" >&2
    exit 2
  fi
done
EFFECTIVE_BATCH_SIZE=$((GPU_COUNT * BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
if [[ "${EFFECTIVE_BATCH_SIZE}" -ne "${GLOBAL_BATCH_SIZE}" ]]; then
  printf 'Global batch mismatch: %s GPUs x batch %s x accumulation %s = %s, '\
'expected %s.\n' \
    "${GPU_COUNT}" "${BATCH_SIZE}" "${GRADIENT_ACCUMULATION_STEPS}" \
    "${EFFECTIVE_BATCH_SIZE}" "${GLOBAL_BATCH_SIZE}" >&2
  exit 2
fi

case "${GPU_COUNT}" in
  6) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml" ;;
  5) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_5gpu.yaml" ;;
  3) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_3gpu.yaml" ;;
esac
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${DEFAULT_ACCELERATE_CONFIG}}"
if [[ ! -f "${ACCELERATE_CONFIG}" ]]; then
  printf 'Missing accelerate config: %s\n' "${ACCELERATE_CONFIG}" >&2
  exit 2
fi

RUN_STAGES="${RUN_STAGES:-high low}"

LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-${LORA_RANK}}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
DATASET_REPEAT="${DATASET_REPEAT:-1}"
TRAIN_SEED="${TRAIN_SEED:-17}"
DATA_SEED="${DATA_SEED:-${TRAIN_SEED}}"
FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING:-1}"
DISABLE_INLINE_VALIDATION="${DISABLE_INLINE_VALIDATION:-1}"
SAVE_STEPS="${SAVE_STEPS:-250}"
SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS:-250}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-1}"
USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"
GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-297}"
ALLOW_EXISTING_OUTPUT="${ALLOW_EXISTING_OUTPUT:-0}"
SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE:-1}"
ENABLE_CSV_LOG="${ENABLE_CSV_LOG:-1}"
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"
HIGH_RESUME_TRAINING_STATE="${HIGH_RESUME_TRAINING_STATE:-}"
LOW_RESUME_TRAINING_STATE="${LOW_RESUME_TRAINING_STATE:-}"
MAX_PIXELS=$((WIDTH * HEIGHT))
GPU_PROVENANCE="${CUDA_VISIBLE_DEVICES//,/-}"
RECIPE_PROVENANCE="gpu${GPU_PROVENANCE}_p${GPU_COUNT}_b${BATCH_SIZE}_a${GRADIENT_ACCUMULATION_STEPS}_gbs${GLOBAL_BATCH_SIZE}_ts${TRAIN_SEED}_ds${DATA_SEED}_gc${USE_GRADIENT_CHECKPOINTING}_aco${USE_GRADIENT_CHECKPOINTING_OFFLOAD}_cut${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}_lr${LEARNING_RATE}_e${NUM_EPOCHS}_rep${DATASET_REPEAT}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/models/train/finebio_step2_v5_wan22_i2v_a14b_r${LORA_RANK}_${WIDTH}x${HEIGHT}_${NUM_FRAMES}f_${RECIPE_PROVENANCE}}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/finebio_step2_v5_wan22_i2v_a14b_r${LORA_RANK}_${WIDTH}x${HEIGHT}_${NUM_FRAMES}f_${RECIPE_PROVENANCE}}"

for positive_name in LORA_RANK LORA_ALPHA; do
  positive_value="${!positive_name}"
  if [[ ! "${positive_value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer; got %s.\n' \
      "${positive_name}" "${positive_value}" >&2
    exit 2
  fi
done
for seed_name in TRAIN_SEED DATA_SEED; do
  seed_value="${!seed_name}"
  if [[ ! "${seed_value}" =~ ^[0-9]+$ ]] || (( seed_value > 4294967295 )); then
    printf '%s must be an integer in 0..4294967295; got %s.\n' \
      "${seed_name}" "${seed_value}" >&2
    exit 2
  fi
done
if [[ "${DATASET_NUM_WORKERS}" != "0" ]]; then
  printf 'Exact Step-2 mid-epoch resume requires DATASET_NUM_WORKERS=0.\n' >&2
  exit 2
fi
for boolean_name in \
  FRAME_BUCKETED_SAMPLING DISABLE_INLINE_VALIDATION \
  USE_GRADIENT_CHECKPOINTING USE_GRADIENT_CHECKPOINTING_OFFLOAD \
  ALLOW_EXISTING_OUTPUT SAVE_TRAINING_STATE ENABLE_CSV_LOG \
  ENABLE_TENSORBOARD_LOG ENABLE_SWANLAB_LOG ENABLE_WANDB_LOG DRY_RUN; do
  boolean_value="${!boolean_name}"
  if [[ "${boolean_value}" != "0" && "${boolean_value}" != "1" ]]; then
    printf '%s must be 0 or 1; got %s.\n' \
      "${boolean_name}" "${boolean_value}" >&2
    exit 2
  fi
done
for positive_name in SAVE_STEPS SAVE_TRAINING_STATE_STEPS; do
  positive_value="${!positive_name}"
  if [[ ! "${positive_value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer; got %s.\n' \
      "${positive_name}" "${positive_value}" >&2
    exit 2
  fi
done
if [[ "${USE_GRADIENT_CHECKPOINTING}" != "1" ]]; then
  printf 'Step-2 production requires gradient checkpointing for every clip.\n' >&2
  exit 2
fi
if [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" != "1" ]]; then
  printf 'The Step-2 cutoff requires activation-checkpoint CPU offload to be enabled.\n' >&2
  exit 2
fi
if [[ ! "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES must be a positive integer; got %s.\n' \
    "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" >&2
  exit 2
fi
if (( (GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES - 1) % 4 != 0 )); then
  printf 'The Step-2 activation-offload cutoff must satisfy 4n+1; got %s.\n' \
    "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" >&2
  exit 2
fi
if (( GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES > NUM_FRAMES )); then
  printf 'The Step-2 activation-offload cutoff %s exceeds NUM_FRAMES=%s.\n' \
    "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" "${NUM_FRAMES}" >&2
  exit 2
fi
export PYTHONHASHSEED="${TRAIN_SEED}"
if [[ -z "${RUN_STAGES//[[:space:]]/}" ]]; then
  printf 'RUN_STAGES must not be empty.\n' >&2
  exit 2
fi
declare -A SEEN_RUN_STAGES=()
for stage in ${RUN_STAGES}; do
  case "${stage}" in
    high|low) ;;
    *)
      printf 'RUN_STAGES may contain only high and low; got %s.\n' "${stage}" >&2
      exit 2
      ;;
  esac
  if [[ -n "${SEEN_RUN_STAGES[${stage}]:-}" ]]; then
    printf 'RUN_STAGES contains duplicate stage %s.\n' "${stage}" >&2
    exit 2
  fi
  SEEN_RUN_STAGES["${stage}"]=1
done

printf '%s\n' \
  "Wan2.2 I2V A14B FineBio Step-2 v5 LoRA" \
  "dataset=${DATASET_ROOT}" \
  "materialized_resolution=${WIDTH}x${HEIGHT} fps=verified-by-handoff loader_frame_ceiling=${NUM_FRAMES}" \
  "temporal_policy=variable-length 4n+1, no truncation, no temporal padding" \
  "sampling=global exact-length groups plus pooled similar-length remainders, globally group-shuffled; no curriculum" \
  "gpus=${CUDA_VISIBLE_DEVICES} processes=${GPU_COUNT} per_device_batch=${BATCH_SIZE} gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS} global_batch=${EFFECTIVE_BATCH_SIZE}" \
  "seed=${TRAIN_SEED} data_seed=${DATA_SEED} pythonhashseed=${PYTHONHASHSEED} frame_bucketed_sampling=${FRAME_BUCKETED_SAMPLING}" \
  "memory_policy=gradient_checkpointing_all_clips; activation_checkpoint_cpu_offload_when_synchronized_global_max_frames>=${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}; model_cpu_offload=disabled" \
  "rank=${LORA_RANK} alpha=${LORA_ALPHA} dropout=${LORA_DROPOUT}" \
  "targets=${LORA_TARGET_MODULES}" \
  "optimizer=AdamW learning_rate=${LEARNING_RATE} weight_decay=${WEIGHT_DECAY} scheduler=constant" \
  "epochs=${NUM_EPOCHS} repeat=${DATASET_REPEAT} save_steps=${SAVE_STEPS} save_training_state_steps=${SAVE_TRAINING_STATE_STEPS} disable_inline_validation=${DISABLE_INLINE_VALIDATION} workers=${DATASET_NUM_WORKERS}" \
  "output=${OUTPUT_ROOT} run_root=${RUN_ROOT}" \
  "stages=${RUN_STAGES} accelerate_config=${ACCELERATE_CONFIG}" \
  "save_training_state=${SAVE_TRAINING_STATE}"

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%s\n' "dry_run=1 finalizer_rehash_media=skipped"
  exit 0
fi

mkdir -p "${RUN_ROOT}/logs"
exec 9>"${RUN_ROOT}/.launch.lock"
if ! flock -n 9; then
  printf 'Another real launch holds the run lock: %s\n' \
    "${RUN_ROOT}/.launch.lock" >&2
  exit 2
fi

"${PYTHON}" "${FINALIZER}" \
  --action verify \
  --dataset-root "${DATASET_ROOT}" \
  --rehash-media \
  --training-width "${WIDTH}" \
  --training-height "${HEIGHT}" \
  --training-num-frames "${NUM_FRAMES}" \
  --training-batch-size "${BATCH_SIZE}"

for stage in ${RUN_STAGES}; do
  case "${stage}" in
    high) stage_resume="${HIGH_RESUME_TRAINING_STATE}" ;;
    low) stage_resume="${LOW_RESUME_TRAINING_STATE}" ;;
  esac
  stage_output="${OUTPUT_ROOT}/${stage}_noise"
  if [[ -d "${stage_output}" ]] && find "${stage_output}" -mindepth 1 -print -quit | grep -q .; then
    if [[ "${ALLOW_EXISTING_OUTPUT}" != "1" ]]; then
      printf 'Refusing non-empty output directory: %s\n' "${stage_output}" >&2
      printf 'Set ALLOW_EXISTING_OUTPUT=1 only for an intentional continuation.\n' >&2
      exit 2
    fi
  fi
  mkdir -p "${stage_output}"
  log="${RUN_ROOT}/logs/${stage}_noise.log"
  printf '[%s] starting %s-noise expert\n' "$(date -u +%FT%TZ)" "${stage}" \
    | tee -a "${log}"
  WAN_NOISE_STAGE="${stage}" \
  DATASET_ROOT="${DATASET_ROOT}" \
  METADATA_PATH="${DATASET_ROOT}/metadata_train.csv" \
  VALIDATION_METADATA_PATH="${DATASET_ROOT}/metadata_test.csv" \
  OUTPUT_PATH="${stage_output}" \
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
  HEIGHT="${HEIGHT}" \
  WIDTH="${WIDTH}" \
  MAX_PIXELS="${MAX_PIXELS}" \
  NUM_FRAMES="${NUM_FRAMES}" \
  LORA_RANK="${LORA_RANK}" \
  LORA_ALPHA="${LORA_ALPHA}" \
  LORA_DROPOUT="${LORA_DROPOUT}" \
  LORA_TARGET_MODULES="${LORA_TARGET_MODULES}" \
  LEARNING_RATE="${LEARNING_RATE}" \
  WEIGHT_DECAY="${WEIGHT_DECAY}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
  NUM_EPOCHS="${NUM_EPOCHS}" \
  DATASET_REPEAT="${DATASET_REPEAT}" \
  TRAIN_SEED="${TRAIN_SEED}" \
  DATA_SEED="${DATA_SEED}" \
  FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING}" \
  DISABLE_INLINE_VALIDATION="${DISABLE_INLINE_VALIDATION}" \
  SAVE_STEPS="${SAVE_STEPS}" \
  SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS}" \
  DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS}" \
  USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING}" \
  USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" \
  GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" \
  ENABLE_CSV_LOG="${ENABLE_CSV_LOG}" \
  ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG}" \
  ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG}" \
  ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG}" \
  SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE}" \
  RESUME_TRAINING_STATE="${stage_resume}" \
  bash "${TRAIN}" 2>&1 | tee -a "${log}"
  printf '[%s] completed %s-noise expert\n' "$(date -u +%FT%TZ)" "${stage}" \
    | tee -a "${log}"
done
