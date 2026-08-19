#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${REPO_ROOT}/.venv-biolab-wan/bin/python"
PREPARE="${REPO_ROOT}/examples/wanvideo/biolab_lora/prepare_finebio_atomic_phase_wan22_dataset.py"
TRAIN="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/finebio_atomic_phase_wan22_16fps_512x384}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export CUDA_VISIBLE_DEVICES

IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
GPU_COUNT="${#GPU_IDS[@]}"
PER_DEVICE_BATCH_SIZE=1
case "${GPU_COUNT}" in
  6) DEFAULT_GLOBAL_BATCH_SIZE=6; DEFAULT_GRADIENT_ACCUMULATION_STEPS=1 ;;
  5) DEFAULT_GLOBAL_BATCH_SIZE=5; DEFAULT_GRADIENT_ACCUMULATION_STEPS=1 ;;
  3) DEFAULT_GLOBAL_BATCH_SIZE=6; DEFAULT_GRADIENT_ACCUMULATION_STEPS=2 ;;
  *)
    printf 'Use 6 GPUs (global batch 6), 5 GPUs (global batch 5), or 3 GPUs (global batch 6); got %s GPUs.\n' "${GPU_COUNT}" >&2
    exit 2
    ;;
esac
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${DEFAULT_GLOBAL_BATCH_SIZE}}"
if [[ -z "${GRADIENT_ACCUMULATION_STEPS:-}" ]]; then
  GRADIENT_ACCUMULATION_STEPS="${DEFAULT_GRADIENT_ACCUMULATION_STEPS}"
fi
EFFECTIVE_BATCH_SIZE=$((GPU_COUNT * PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
if [[ "${EFFECTIVE_BATCH_SIZE}" -ne "${GLOBAL_BATCH_SIZE}" ]]; then
  printf 'Global batch mismatch: %s GPUs x batch %s x accumulation %s = %s, expected %s.\n' \
    "${GPU_COUNT}" "${PER_DEVICE_BATCH_SIZE}" "${GRADIENT_ACCUMULATION_STEPS}" \
    "${EFFECTIVE_BATCH_SIZE}" "${GLOBAL_BATCH_SIZE}" >&2
  exit 2
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs${GLOBAL_BATCH_SIZE}}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs${GLOBAL_BATCH_SIZE}}"

case "${GPU_COUNT}" in
  6) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml" ;;
  5) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_5gpu.yaml" ;;
  3) DEFAULT_ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_3gpu.yaml" ;;
esac
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${DEFAULT_ACCELERATE_CONFIG}}"
RUN_STAGES="${RUN_STAGES:-high low}"

# Wan2.2-native defaults. The two experts use the official DiffSynth timestep
# boundary; 0.358 here is a training boundary, not the inference sigma switch.
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
DATASET_REPEAT="${DATASET_REPEAT:-1}"
SAVE_STEPS="${SAVE_STEPS:-250}"
VALIDATION_STEPS="${VALIDATION_STEPS:-500}"
VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES:-16}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-1}"
USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"
ALLOW_EXISTING_OUTPUT="${ALLOW_EXISTING_OUTPUT:-0}"
SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE:-1}"
HIGH_RESUME_TRAINING_STATE="${HIGH_RESUME_TRAINING_STATE:-}"
LOW_RESUME_TRAINING_STATE="${LOW_RESUME_TRAINING_STATE:-}"

if [[ ! "${LORA_RANK}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'LORA_RANK must be a positive integer; got %s.\n' "${LORA_RANK}" >&2
  exit 2
fi
if [[ ! "${LORA_ALPHA}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'LORA_ALPHA must be a positive integer; got %s.\n' "${LORA_ALPHA}" >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}/logs"
if [[ "${PREPARE_DATASET:-1}" == "1" ]]; then
  "${PYTHON}" "${PREPARE}" --action prepare --output-root "${DATASET_ROOT}"
else
  "${PYTHON}" "${PREPARE}" --action verify --output-root "${DATASET_ROOT}"
fi

printf '%s\n' \
  "Wan2.2 I2V A14B FineBio atomic-phase LoRA" \
  "dataset=${DATASET_ROOT}" \
  "resolution=512x384 fps=16 frames=81..337 (full prepared clips)" \
  "gpus=${CUDA_VISIBLE_DEVICES} processes=${GPU_COUNT} per_device_batch=${PER_DEVICE_BATCH_SIZE} gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS} global_batch=${EFFECTIVE_BATCH_SIZE}" \
  "rank=${LORA_RANK} alpha=${LORA_ALPHA} dropout=${LORA_DROPOUT}" \
  "targets=${LORA_TARGET_MODULES}" \
  "optimizer=AdamW learning_rate=${LEARNING_RATE} weight_decay=${WEIGHT_DECAY} scheduler=constant" \
  "epochs=${NUM_EPOCHS} repeat=${DATASET_REPEAT} save_steps=${SAVE_STEPS} validation_steps=${VALIDATION_STEPS} validation_batches_per_rank=${VALIDATION_NUM_BATCHES}" \
  "output=${OUTPUT_ROOT} run_root=${RUN_ROOT}" \
  "stages=${RUN_STAGES} accelerate_config=${ACCELERATE_CONFIG}" \
  "save_training_state=${SAVE_TRAINING_STATE}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

for stage in ${RUN_STAGES}; do
  case "${stage}" in
    high)
      stage_resume="${HIGH_RESUME_TRAINING_STATE}"
      ;;
    low)
      stage_resume="${LOW_RESUME_TRAINING_STATE}"
      ;;
    *)
      printf 'RUN_STAGES may contain only high and low; got %s.\n' "${stage}" >&2
      exit 2
      ;;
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
  printf '[%s] starting %s-noise expert\n' "$(date -u +%FT%TZ)" "${stage}" | tee -a "${log}"
  WAN_NOISE_STAGE="${stage}" \
  DATASET_ROOT="${DATASET_ROOT}" \
  METADATA_PATH="${DATASET_ROOT}/metadata_train.csv" \
  VALIDATION_METADATA_PATH="${DATASET_ROOT}/metadata_test.csv" \
  OUTPUT_PATH="${stage_output}" \
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
  HEIGHT=384 \
  WIDTH=512 \
  MAX_PIXELS=196608 \
  NUM_FRAMES=337 \
  LORA_RANK="${LORA_RANK}" \
  LORA_ALPHA="${LORA_ALPHA}" \
  LORA_DROPOUT="${LORA_DROPOUT}" \
  LORA_TARGET_MODULES="${LORA_TARGET_MODULES}" \
  LEARNING_RATE="${LEARNING_RATE}" \
  WEIGHT_DECAY="${WEIGHT_DECAY}" \
  BATCH_SIZE="${PER_DEVICE_BATCH_SIZE}" \
  GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
  NUM_EPOCHS="${NUM_EPOCHS}" \
  DATASET_REPEAT="${DATASET_REPEAT}" \
  SAVE_STEPS="${SAVE_STEPS}" \
  VALIDATION_STEPS="${VALIDATION_STEPS}" \
  VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES}" \
  DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS}" \
  USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING}" \
  USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" \
  ENABLE_CSV_LOG=1 \
  ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}" \
  ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}" \
  ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}" \
  SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE}" \
  RESUME_TRAINING_STATE="${stage_resume}" \
  bash "${TRAIN}" 2>&1 | tee -a "${log}"
  printf '[%s] completed %s-noise expert\n' "$(date -u +%FT%TZ)" "${stage}" | tee -a "${log}"
done
