#!/usr/bin/env bash
set -euo pipefail

# Full-weight sibling of the completed FineBio LoRA length curriculum.
#
# Each expert is an independent weights-only chain:
#   base Wan2.2 -> cumulative <=121f -> <=161f -> <=337f
#
# Optimizer/scheduler state restarts at every curriculum boundary. Exact
# distributed resume is intentionally disabled until native ZeRO state
# persistence has been implemented and interruption-tested.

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

require_nonempty_file() {
  local path="$1"
  [[ -f "${path}" && -s "${path}" ]] || die "Missing or empty file: ${path}"
}

sha256_file() {
  sha256sum -- "$1" | awk '{print $1}'
}

stage_number_for_limit() {
  case "$1" in
    121) printf '1\n' ;;
    161) printf '2\n' ;;
    337) printf '3\n' ;;
    *) die "Unsupported curriculum frame limit: $1" ;;
  esac
}

expected_steps_for_limit() {
  case "$1" in
    121) printf '259\n' ;;
    161) printf '637\n' ;;
    337) printf '816\n' ;;
    *) die "Unsupported curriculum frame limit: $1" ;;
  esac
}

expected_padding_for_limit() {
  case "$1" in
    121) printf '5\n' ;;
    161) printf '4\n' ;;
    337) printf '1\n' ;;
    *) die "Unsupported curriculum frame limit: $1" ;;
  esac
}

previous_limit() {
  case "$1" in
    121) printf '\n' ;;
    161) printf '121\n' ;;
    337) printf '161\n' ;;
    *) die "Unsupported curriculum frame limit: $1" ;;
  esac
}

metadata_for_limit() {
  printf '%s/metadata_train_le%s.csv\n' "${CURRICULUM_ROOT}" "$1"
}

stage_output_for() {
  local noise_stage="$1"
  local frame_limit="$2"
  printf '%s/%s_noise/stage%s_le%sf\n' \
    "${OUTPUT_ROOT}" "${noise_stage}" \
    "$(stage_number_for_limit "${frame_limit}")" "${frame_limit}"
}

stage_log_for() {
  local noise_stage="$1"
  local frame_limit="$2"
  printf '%s/logs/%s_noise_stage%s_le%sf.log\n' \
    "${RUN_ROOT}" "${noise_stage}" \
    "$(stage_number_for_limit "${frame_limit}")" "${frame_limit}"
}

base_index_for() {
  local noise_stage="$1"
  printf '%s/%s_noise_model/diffusion_pytorch_model.safetensors.index.json\n' \
    "${MODEL_DIR}" "${noise_stage}"
}

validate_full_checkpoint() {
  local noise_stage="$1"
  local checkpoint="$2"
  require_nonempty_file "${checkpoint}"
  "${PYTHON}" "${FULL_CHECKPOINT_VALIDATOR}" \
    --checkpoint "${checkpoint}" \
    --base-index "$(base_index_for "${noise_stage}")"
}

assert_finalized_stage() {
  local noise_stage="$1"
  local stage_output="$2"
  local completion="${stage_output}/COMPLETED"
  local final_link="${stage_output}/final.safetensors"
  local checksum_file="${stage_output}/final.safetensors.sha256"
  local expected_checksum
  local actual_checksum

  require_nonempty_file "${completion}"
  [[ -L "${final_link}" ]] \
    || die "Missing final-checkpoint symlink: ${final_link}"
  require_nonempty_file "${final_link}"
  require_nonempty_file "${checksum_file}"
  expected_checksum="$(awk 'NR == 1 {print $1}' "${checksum_file}")"
  [[ "${expected_checksum}" =~ ^[0-9a-f]{64}$ ]] \
    || die "Invalid final checkpoint checksum in ${checksum_file}."
  actual_checksum="$(sha256_file "${final_link}")"
  [[ "${actual_checksum}" == "${expected_checksum}" ]] \
    || die "Final checkpoint checksum drift in ${stage_output}."
  validate_full_checkpoint "${noise_stage}" "${final_link}"
}

assert_dataset_unchanged() {
  local current
  local frame_limit expected
  current="$(sha256_file "${CURRICULUM_MANIFEST}")"
  [[ "${current}" == "${CURRICULUM_MANIFEST_SHA256}" ]] \
    || die "Curriculum manifest changed after preflight."
  current="$(sha256_file "${VALIDATION_METADATA}")"
  [[ "${current}" == "${VALIDATION_METADATA_SHA256}" ]] \
    || die "Fixed validation metadata changed after preflight."
  for frame_limit in 121 161 337; do
    current="$(sha256_file "$(metadata_for_limit "${frame_limit}")")"
    case "${frame_limit}" in
      121) expected="${METADATA_121_SHA256}" ;;
      161) expected="${METADATA_161_SHA256}" ;;
      337) expected="${METADATA_337_SHA256}" ;;
    esac
    [[ "${current}" == "${expected}" ]] \
      || die "Stage <=${frame_limit} metadata changed after preflight."
  done
}

write_stage_contract() {
  local noise_stage="$1"
  local frame_limit="$2"
  local metadata_path="$3"
  local metadata_sha256="$4"
  local stage_output="$5"
  local stage_log="$6"
  local warm_checkpoint="$7"
  local warm_checkpoint_sha256="$8"

  printf '%s\n' \
    "contract_version=1" \
    "recipe=finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full" \
    "training_mode=full_weight" \
    "trainable_model=dit" \
    "trainable_precision=bf16" \
    "curriculum_version=curriculum_length_121_161_337_v1" \
    "curriculum_semantics=cumulative_le121_then_le161_then_le337" \
    "transition_semantics=full_weights_only_optimizer_scheduler_restart" \
    "exact_resume_semantics=disabled_pending_native_zero_state_support" \
    "noise_stage=${noise_stage}" \
    "base_expert_index=$(base_index_for "${noise_stage}")" \
    "base_expert_index_sha256=$(sha256_file "$(base_index_for "${noise_stage}")")" \
    "curriculum_stage=$(stage_number_for_limit "${frame_limit}")" \
    "curriculum_max_frames=${frame_limit}" \
    "expected_optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
    "expected_padding_duplicates=$(expected_padding_for_limit "${frame_limit}")" \
    "dataset_root=${DATASET_ROOT}" \
    "curriculum_manifest=${CURRICULUM_MANIFEST}" \
    "curriculum_manifest_sha256=${CURRICULUM_MANIFEST_SHA256}" \
    "training_metadata=${metadata_path}" \
    "training_metadata_sha256=${metadata_sha256}" \
    "validation_metadata=${VALIDATION_METADATA}" \
    "validation_metadata_sha256=${VALIDATION_METADATA_SHA256}" \
    "validation_contract=fixed_48_rows_epoch_end_only" \
    "width=512" \
    "height=384" \
    "max_pixels=196608" \
    "loader_num_frames=337" \
    "frame_bucketed_sampling=1" \
    "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}" \
    "num_processes=6" \
    "per_device_batch_size=1" \
    "gradient_accumulation_steps=1" \
    "global_batch_size=6" \
    "learning_rate=1e-6" \
    "weight_decay=0.01" \
    "scheduler=true_constant_no_warmup" \
    "gradient_clipping=1.0" \
    "fail_on_nonfinite_loss=1" \
    "num_epochs=1" \
    "dataset_repeat=1" \
    "train_seed=17" \
    "data_seed=17" \
    "gradient_checkpointing=1" \
    "memory_profile=${FULL_MEMORY_PROFILE}" \
    "optimizer_param_group_max_numel=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}" \
    "torch_version=${TORCH_VERSION}" \
    "torch_cuda_version=${TORCH_CUDA_VERSION}" \
    "accelerate_version=${ACCELERATE_VERSION}" \
    "transformers_version=${TRANSFORMERS_VERSION}" \
    "deepspeed_version=${DEEPSPEED_VERSION}" \
    "accelerate_config=${ACCELERATE_CONFIG}" \
    "accelerate_config_sha256=${ACCELERATE_CONFIG_SHA256}" \
    "frozen_t5_vae_fp8=${FP8_FROZEN_MODELS}" \
    "fp8_zero3_probe_acknowledged=${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" \
    "checkpoint_policy=final_weights_only_no_complete_training_state" \
    "save_steps=1000000" \
    "warm_start_checkpoint=${warm_checkpoint:-none}" \
    "warm_start_checkpoint_sha256=${warm_checkpoint_sha256:-none}" \
    "output_path=${stage_output}" \
    "stage_log=${stage_log}" \
    "orchestrator_log=${ORCHESTRATOR_LOG}" \
    "generic_trainer=${TRAIN}" \
    "generic_trainer_sha256=${TRAIN_SHA256}" \
    "curriculum_builder=${CURRICULUM_BUILDER}" \
    "curriculum_builder_sha256=${CURRICULUM_BUILDER_SHA256}" \
    "launcher=${BASH_SOURCE[0]}" \
    "launcher_sha256=${LAUNCHER_SHA256}"
}

select_final_checkpoint() {
  local stage_output="$1"
  local frame_limit="$2"
  local expected="step-$(expected_steps_for_limit "${frame_limit}").safetensors"
  local checkpoint

  checkpoint="$(
    find "${stage_output}" -maxdepth 1 -type f \
      \( -name 'step-*.safetensors' -o -name 'epoch-*.safetensors' \) \
      -printf '%f\n' | sort -V | tail -n 1
  )"
  [[ -n "${checkpoint}" ]] \
    || die "Trainer wrote no full checkpoint in ${stage_output}."
  [[ "${checkpoint}" == "${expected}" ]] \
    || die "Expected final checkpoint ${expected}, found ${checkpoint}."
  printf '%s/%s\n' "${stage_output}" "${checkpoint}"
}

ACTIVE_TRAIN_PID=""
ACTIVE_TRAIN_PGID=""
ACTIVE_STAGE_LOG=""
ACTIVE_STAGE_OUTPUT=""

active_training_group_exists() {
  local pgid="${ACTIVE_TRAIN_PGID:-}"
  [[ "${pgid}" =~ ^[1-9][0-9]*$ ]] || return 1
  ps -eo pgid=,stat= 2>/dev/null \
    | awk -v target="${pgid}" '
        $1 == target && $2 !~ /^Z/ { found = 1 }
        END { exit(found ? 0 : 1) }
      '
}

wait_for_active_training_group_exit() {
  local attempt
  for ((attempt = 0; attempt < SUCCESSFUL_TRAIN_GROUP_DRAIN_SECONDS; attempt++)); do
    active_training_group_exists || return 0
    sleep 1
  done
  ! active_training_group_exists
}

clear_active_training() {
  ACTIVE_TRAIN_PID=""
  ACTIVE_TRAIN_PGID=""
  ACTIVE_STAGE_LOG=""
  ACTIVE_STAGE_OUTPUT=""
}

record_active_interruption() {
  local reason="$1"
  local message
  message="[$(date -u +%FT%TZ)] INTERRUPTED active training: ${reason}; pid=${ACTIVE_TRAIN_PID} pgid=${ACTIVE_TRAIN_PGID}"
  if [[ -n "${ACTIVE_STAGE_LOG}" ]]; then
    printf '%s\n' "${message}" >>"${ACTIVE_STAGE_LOG}" || true
  fi
  if [[ -n "${ACTIVE_STAGE_OUTPUT}" && -d "${ACTIVE_STAGE_OUTPUT}" ]]; then
    printf '%s\n' "${message}" \
      >>"${ACTIVE_STAGE_OUTPUT}/FAILED_ATTEMPTS.log" || true
  fi
}

terminate_active_training() {
  local reason="${1:-launcher_exit}"
  local pid="${ACTIVE_TRAIN_PID:-}"
  local pgid="${ACTIVE_TRAIN_PGID:-}"
  local attempt

  if [[ ! "${pid}" =~ ^[1-9][0-9]*$ || ! "${pgid}" =~ ^[1-9][0-9]*$ ]]; then
    clear_active_training
    return 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null && ! active_training_group_exists; then
    wait "${pid}" 2>/dev/null || true
    clear_active_training
    return 0
  fi

  record_active_interruption "${reason}"
  kill -TERM -- "-${pgid}" 2>/dev/null || true
  for ((attempt = 0; attempt < 20; attempt++)); do
    active_training_group_exists || break
    sleep 1
  done
  if active_training_group_exists; then
    printf '[%s] forcing active training process group %s to exit\n' \
      "$(date -u +%FT%TZ)" "${pgid}" >>"${ACTIVE_STAGE_LOG}" || true
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  fi
  wait "${pid}" 2>/dev/null || true
  clear_active_training
}

handle_launcher_signal() {
  local signal_name="$1"
  local exit_status="$2"
  terminate_active_training "launcher_received_${signal_name}"
  trap - EXIT HUP INT TERM
  exit "${exit_status}"
}

DRY_RUN="${DRY_RUN:-0}"
FINALIZE_EXISTING_SUCCESSFUL_STAGE="${FINALIZE_EXISTING_SUCCESSFUL_STAGE:-0}"
SUCCESSFUL_TRAIN_GROUP_DRAIN_SECONDS="${SUCCESSFUL_TRAIN_GROUP_DRAIN_SECONDS:-30}"
FULL_MEMORY_PROFILE="${FULL_MEMORY_PROFILE:-zero2}"
FP8_FROZEN_MODELS="${FP8_FROZEN_MODELS:-0}"
ALLOW_UNVERIFIED_FP8_WITH_ZERO3="${ALLOW_UNVERIFIED_FP8_WITH_ZERO3:-0}"
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"
MIN_FREE_DISK_GIB="${MIN_FREE_DISK_GIB:-220}"

for boolean_name in \
  DRY_RUN FINALIZE_EXISTING_SUCCESSFUL_STAGE \
  FP8_FROZEN_MODELS ALLOW_UNVERIFIED_FP8_WITH_ZERO3 \
  ENABLE_TENSORBOARD_LOG ENABLE_SWANLAB_LOG ENABLE_WANDB_LOG; do
  require_boolean "${boolean_name}"
done
require_positive_integer MIN_FREE_DISK_GIB
require_positive_integer SUCCESSFUL_TRAIN_GROUP_DRAIN_SECONDS

if [[ "${FP8_FROZEN_MODELS}" == "1" \
   && "${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" != "1" ]]; then
  die "Frozen-model FP8 with ZeRO-3 requires ALLOW_UNVERIFIED_FP8_WITH_ZERO3=1 for a monitored probe."
fi

if [[ -n "${SAVE_TRAINING_STATE_STEPS:-}" \
   || -n "${RESUME_TRAINING_STATE:-}" \
   || "${SAVE_TRAINING_STATE:-0}" != "0" ]]; then
  die "Complete training-state save/resume is disabled for full-weight ZeRO runs."
fi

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
    die "FULL_MEMORY_PROFILE must be zero2, zero2_cpu_offload, zero3, or zero3_cpu_offload."
    ;;
esac
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${DEFAULT_ACCELERATE_CONFIG}}"
if [[ "${FULL_MEMORY_PROFILE}" == zero2* ]]; then
  DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL=500000000
else
  DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL=""
fi
OPTIMIZER_PARAM_GROUP_MAX_NUMEL="${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-${DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL}}"
if [[ -n "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}" ]]; then
  require_positive_integer OPTIMIZER_PARAM_GROUP_MAX_NUMEL
fi

DEFAULT_DATASET_ROOT="/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
DATASET_ROOT="${DATASET_ROOT:-${DEFAULT_DATASET_ROOT}}"
[[ -d "${DATASET_ROOT}" ]] || die "Missing FineBio v5 dataset root: ${DATASET_ROOT}"
DATASET_ROOT="$(realpath -e "${DATASET_ROOT}")"
CURRICULUM_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"
CURRICULUM_MANIFEST="${CURRICULUM_ROOT}/CURRICULUM_MANIFEST.json"
VALIDATION_METADATA="${CURRICULUM_ROOT}/metadata_validation_fixed48.csv"

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
MODEL_DIR="${MODEL_BASE}/${MODEL_ID}"

CURRICULUM_BUILDER="${REPO_ROOT}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_length_curriculum.py"
TRAIN="${REPO_ROOT}/examples/wanvideo/biolab_full/train_wan22_i2v_a14b_full.sh"
CONFIG_VALIDATOR="${REPO_ROOT}/examples/wanvideo/biolab_full/validate_deepspeed_config.py"
FULL_CHECKPOINT_VALIDATOR="${REPO_ROOT}/examples/wanvideo/biolab_full/validate_wan_a14b_full_checkpoint.py"
LEDGER_VALIDATOR="${REPO_ROOT}/examples/wanvideo/biolab_full/validate_finebio_epoch_ledger.py"

for required_path in \
  "${CURRICULUM_BUILDER}" "${TRAIN}" "${CONFIG_VALIDATOR}" \
  "${FULL_CHECKPOINT_VALIDATOR}" "${LEDGER_VALIDATOR}" \
  "${ACCELERATE_CONFIG}"; do
  [[ -f "${required_path}" ]] || die "Missing launcher dependency: ${required_path}"
done
for noise_stage in high low; do
  require_nonempty_file "$(base_index_for "${noise_stage}")"
done

biolab_activate_env
PYTHON="${PYTHON:-${BIOLAB_PYTHON}}"
[[ -x "${PYTHON}" ]] || die "Python environment is not executable: ${PYTHON}"
mapfile -t RUNTIME_VERSIONS < <("${PYTHON}" -c '
import importlib.metadata as metadata
import torch

print(torch.__version__)
print(torch.version.cuda or "none")
print(metadata.version("accelerate"))
print(metadata.version("transformers"))
print(metadata.version("deepspeed"))
')
[[ "${#RUNTIME_VERSIONS[@]}" -eq 5 ]] \
  || die "Unable to record the training-stack versions."
TORCH_VERSION="${RUNTIME_VERSIONS[0]}"
TORCH_CUDA_VERSION="${RUNTIME_VERSIONS[1]}"
ACCELERATE_VERSION="${RUNTIME_VERSIONS[2]}"
TRANSFORMERS_VERSION="${RUNTIME_VERSIONS[3]}"
DEEPSPEED_VERSION="${RUNTIME_VERSIONS[4]}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
[[ "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+){5}$ ]] \
  || die "Production curriculum requires exactly six comma-separated GPU IDs."
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
declare -A SEEN_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  [[ -z "${SEEN_GPU_IDS[${gpu_id}]:-}" ]] \
    || die "CUDA_VISIBLE_DEVICES contains duplicate GPU ID ${gpu_id}."
  SEEN_GPU_IDS["${gpu_id}"]=1
done
export CUDA_VISIBLE_DEVICES

RUN_NOISE_STAGES="${RUN_NOISE_STAGES:-high low}"
RUN_CURRICULUM_STAGES="${RUN_CURRICULUM_STAGES:-121 161 337}"
[[ -n "${RUN_NOISE_STAGES//[[:space:]]/}" ]] \
  || die "RUN_NOISE_STAGES must not be empty."
[[ -n "${RUN_CURRICULUM_STAGES//[[:space:]]/}" ]] \
  || die "RUN_CURRICULUM_STAGES must not be empty."

declare -A SEEN_NOISE_STAGES=()
for noise_stage in ${RUN_NOISE_STAGES}; do
  case "${noise_stage}" in
    high|low) ;;
    *) die "RUN_NOISE_STAGES may contain only high and low." ;;
  esac
  [[ -z "${SEEN_NOISE_STAGES[${noise_stage}]:-}" ]] \
    || die "RUN_NOISE_STAGES contains duplicate ${noise_stage}."
  SEEN_NOISE_STAGES["${noise_stage}"]=1
done

last_stage_number=0
for frame_limit in ${RUN_CURRICULUM_STAGES}; do
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  (( stage_number > last_stage_number )) \
    || die "RUN_CURRICULUM_STAGES must be an ascending subset of '121 161 337'."
  last_stage_number="${stage_number}"
done

OUTPUT_PROFILE="${FULL_MEMORY_PROFILE}_bf16"
if [[ "${FP8_FROZEN_MODELS}" == "1" ]]; then
  OUTPUT_PROFILE="${OUTPUT_PROFILE}_fp8_frozen_t5_vae"
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_full_${OUTPUT_PROFILE}_6gpu_seed17_length_curriculum_v1}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/finebio_step2_v5_512x384_wan22_i2v_a14b_full_${OUTPUT_PROFILE}_6gpu_seed17_length_curriculum_v1}"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
RUN_ROOT="$(realpath -m "${RUN_ROOT}")"
[[ "${OUTPUT_ROOT}" != "${RUN_ROOT}" ]] \
  || die "OUTPUT_ROOT and RUN_ROOT must be distinct."
[[ "${OUTPUT_ROOT}" != "${REPO_ROOT}" && "${RUN_ROOT}" != "${REPO_ROOT}" ]] \
  || die "Output roots must not equal the repository root."
[[ "${OUTPUT_ROOT}" != "${DATASET_ROOT}" && "${RUN_ROOT}" != "${DATASET_ROOT}" ]] \
  || die "Output roots must not equal the dataset root."

command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required."
command -v realpath >/dev/null 2>&1 || die "realpath is required."
command -v flock >/dev/null 2>&1 || die "flock is required."
command -v setsid >/dev/null 2>&1 || die "setsid is required."
command -v ps >/dev/null 2>&1 || die "ps is required."
command -v tee >/dev/null 2>&1 || die "tee is required."

"${PYTHON}" "${CURRICULUM_BUILDER}" \
  --action verify \
  --dataset-root "${DATASET_ROOT}"
"${PYTHON}" "${CONFIG_VALIDATOR}" \
  --accelerate-config "${ACCELERATE_CONFIG}" \
  --profile "${FULL_MEMORY_PROFILE}" \
  --expected-processes 6

for required_file in \
  "${CURRICULUM_MANIFEST}" \
  "$(metadata_for_limit 121)" \
  "$(metadata_for_limit 161)" \
  "$(metadata_for_limit 337)" \
  "${VALIDATION_METADATA}"; do
  require_nonempty_file "${required_file}"
done

CURRICULUM_MANIFEST_SHA256="$(sha256_file "${CURRICULUM_MANIFEST}")"
METADATA_121_SHA256="$(sha256_file "$(metadata_for_limit 121)")"
METADATA_161_SHA256="$(sha256_file "$(metadata_for_limit 161)")"
METADATA_337_SHA256="$(sha256_file "$(metadata_for_limit 337)")"
VALIDATION_METADATA_SHA256="$(sha256_file "${VALIDATION_METADATA}")"
ACCELERATE_CONFIG_SHA256="$(sha256_file "${ACCELERATE_CONFIG}")"
TRAIN_SHA256="$(sha256_file "${TRAIN}")"
CURRICULUM_BUILDER_SHA256="$(sha256_file "${CURRICULUM_BUILDER}")"
LAUNCHER_SHA256="$(sha256_file "${BASH_SOURCE[0]}")"

printf '%s\n' \
  "FineBio Wan2.2 I2V-A14B full-weight length curriculum" \
  "mode=full_weight trainable_model=dit trainable_precision=bf16" \
  "chain=base -> cumulative<=121f -> full-weights-only<=161f -> full-weights-only<=337f" \
  "high_low_chains=independent optimizer_scheduler_restart_each_stage=1" \
  "memory_profile=${FULL_MEMORY_PROFILE} frozen_t5_vae_fp8=${FP8_FROZEN_MODELS}" \
  "optimizer_param_group_max_numel=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}" \
  "stack=torch-${TORCH_VERSION} cuda-${TORCH_CUDA_VERSION} accelerate-${ACCELERATE_VERSION} transformers-${TRANSFORMERS_VERSION} deepspeed-${DEEPSPEED_VERSION}" \
  "exact_distributed_resume=disabled" \
  "checkpoint_policy=one_final_gathered_bf16_checkpoint_per_stage" \
  "dataset=${DATASET_ROOT}" \
  "validation=${VALIDATION_METADATA}" \
  "gpus=${CUDA_VISIBLE_DEVICES}" \
  "noise_stages=${RUN_NOISE_STAGES}" \
  "curriculum_stages=${RUN_CURRICULUM_STAGES}" \
  "output_root=${OUTPUT_ROOT}" \
  "run_root=${RUN_ROOT}"

if [[ "${DRY_RUN}" == "1" ]]; then
  for noise_stage in ${RUN_NOISE_STAGES}; do
    for frame_limit in ${RUN_CURRICULUM_STAGES}; do
      previous="$(previous_limit "${frame_limit}")"
      if [[ -n "${previous}" ]]; then
        warm_checkpoint="$(stage_output_for "${noise_stage}" "${previous}")/final.safetensors"
      else
        warm_checkpoint="none (staged base ${noise_stage}-noise expert)"
      fi
      printf '%s\n' \
        "dry_run_stage=${noise_stage}:stage$(stage_number_for_limit "${frame_limit}"):le${frame_limit}" \
        "  metadata=$(metadata_for_limit "${frame_limit}")" \
        "  expected_optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
        "  warm_start=${warm_checkpoint}" \
        "  transition=full_weights_only_optimizer_scheduler_restart" \
        "  output=$(stage_output_for "${noise_stage}" "${frame_limit}")" \
        "  log=$(stage_log_for "${noise_stage}" "${frame_limit}")"
    done
  done
  printf 'dry_run=complete; no output, log, lock, provenance, or training artifact was created.\n'
  exit 0
fi

output_parent="$(dirname "${OUTPUT_ROOT}")"
mkdir -p "${output_parent}" "${RUN_ROOT}/logs"
ORCHESTRATOR_LOG="${RUN_ROOT}/logs/curriculum_orchestrator.log"
printf 'durable_orchestrator_log=%s\n' "${ORCHESTRATOR_LOG}" >&2 || true
exec >>"${ORCHESTRATOR_LOG}" 2>&1
printf '[%s] curriculum orchestrator active; pid=%s stages={%s} noise={%s}\n' \
  "$(date -u +%FT%TZ)" "$$" "${RUN_CURRICULUM_STAGES}" "${RUN_NOISE_STAGES}"

available_kib="$(df -Pk "${output_parent}" | awk 'NR == 2 {print $4}')"
required_kib="$((MIN_FREE_DISK_GIB * 1024 * 1024))"
(( available_kib >= required_kib )) \
  || die "Need at least ${MIN_FREE_DISK_GIB} GiB free for gathered full checkpoints; only $((available_kib / 1024 / 1024)) GiB is available."

exec 9>"${RUN_ROOT}/.launch.lock"
if ! flock -n 9; then
  die "Another full curriculum launch holds ${RUN_ROOT}/.launch.lock."
fi
trap 'terminate_active_training launcher_exit' EXIT
trap 'handle_launcher_signal HUP 129' HUP
trap 'handle_launcher_signal INT 130' INT
trap 'handle_launcher_signal TERM 143' TERM


for noise_stage in ${RUN_NOISE_STAGES}; do
  for frame_limit in ${RUN_CURRICULUM_STAGES}; do
    assert_dataset_unchanged
    stage_number="$(stage_number_for_limit "${frame_limit}")"
    metadata_path="$(metadata_for_limit "${frame_limit}")"
    metadata_sha256="$(sha256_file "${metadata_path}")"
    stage_output="$(stage_output_for "${noise_stage}" "${frame_limit}")"
    stage_log="$(stage_log_for "${noise_stage}" "${frame_limit}")"
    stage_contract="${stage_output}/PROVENANCE.txt"
    completion="${stage_output}/COMPLETED"
    previous="$(previous_limit "${frame_limit}")"
    warm_checkpoint=""
    warm_checkpoint_sha256=""
    finalize_existing_stage=0

    if [[ -n "${previous}" ]]; then
      previous_output="$(stage_output_for "${noise_stage}" "${previous}")"
      assert_finalized_stage "${noise_stage}" "${previous_output}"
      warm_checkpoint="${previous_output}/final.safetensors"
      warm_checkpoint_sha256="$(sha256_file "${warm_checkpoint}")"
    fi

    if [[ -d "${stage_output}" ]] \
      && find "${stage_output}" -mindepth 1 -print -quit | grep -q .; then
      if [[ "${FINALIZE_EXISTING_SUCCESSFUL_STAGE}" != "1" ]]; then
        die "Refusing non-empty stage output; exact ZeRO resume is disabled: ${stage_output}"
      fi
      require_nonempty_file "${stage_contract}"
      require_nonempty_file "${stage_log}"
      [[ ! -e "${completion}" \
         && ! -e "${stage_output}/final.safetensors" \
         && ! -e "${stage_output}/final.safetensors.sha256" ]] \
        || die "Recovery requires an unfinalized stage with no final artifacts: ${stage_output}"
      grep -Fxq "training_mode=full_weight" "${stage_contract}" \
        || die "Recovery provenance is not a full-weight run."
      grep -Fxq "noise_stage=${noise_stage}" "${stage_contract}" \
        || die "Recovery provenance noise stage does not match ${noise_stage}."
      grep -Fxq "curriculum_max_frames=${frame_limit}" "${stage_contract}" \
        || die "Recovery provenance frame limit does not match ${frame_limit}."
      grep -Fxq "training_metadata_sha256=${metadata_sha256}" "${stage_contract}" \
        || die "Recovery provenance metadata checksum does not match."
      grep -Fxq "warm_start_checkpoint_sha256=${warm_checkpoint_sha256:-none}" "${stage_contract}" \
        || die "Recovery provenance warm-start checksum does not match."
      finalize_existing_stage=1
    else
      [[ ! -e "${stage_log}" ]] \
        || die "Refusing existing stage log: ${stage_log}"

      mkdir -p "${stage_output}"
      write_stage_contract \
        "${noise_stage}" "${frame_limit}" "${metadata_path}" \
        "${metadata_sha256}" "${stage_output}" "${stage_log}" \
        "${warm_checkpoint}" "${warm_checkpoint_sha256}" \
        >"${stage_contract}"
    fi

    if [[ "${finalize_existing_stage}" == "1" ]]; then
      printf '[%s] recovering successful unfinalized %s-noise full stage %s (<=%sf)\n' \
        "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
        "${frame_limit}" | tee -p -a "${stage_log}"
      training_status=0
    else
      printf '[%s] starting %s-noise full curriculum stage %s (<=%sf)\n' \
        "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
        "${frame_limit}" | tee -p -a "${stage_log}"

      ACTIVE_STAGE_LOG="${stage_log}"
      ACTIVE_STAGE_OUTPUT="${stage_output}"
      FULL_MEMORY_PROFILE="${FULL_MEMORY_PROFILE}" \
        OPTIMIZER_PARAM_GROUP_MAX_NUMEL="${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}" \
        FP8_FROZEN_MODELS="${FP8_FROZEN_MODELS}" \
        ALLOW_UNVERIFIED_FP8_WITH_ZERO3="${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" \
        FAIL_ON_NONFINITE_LOSS=1 \
        TRUE_CONSTANT_LR=1 \
        WAN_NOISE_STAGE="${noise_stage}" \
        DATASET_ROOT="${DATASET_ROOT}" \
        METADATA_PATH="${metadata_path}" \
        VALIDATION_METADATA_PATH="${VALIDATION_METADATA}" \
        OUTPUT_PATH="${stage_output}" \
        ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
        DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}" \
        HEIGHT=384 WIDTH=512 MAX_PIXELS=196608 NUM_FRAMES=337 \
        LEARNING_RATE=1e-6 WEIGHT_DECAY=0.01 \
        BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=1 \
        NUM_EPOCHS=1 DATASET_REPEAT=1 DATASET_NUM_WORKERS=0 \
        TRAIN_SEED=17 DATA_SEED=17 FRAME_BUCKETED_SAMPLING=1 \
        DISABLE_INLINE_VALIDATION=0 VALIDATION_STEPS=0 \
        VALIDATION_NUM_BATCHES=8 SAVE_STEPS=1000000 \
        ENABLE_CSV_LOG=1 \
        ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG}" \
        ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG}" \
        ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG}" \
        SAVE_TRAINING_STATE=0 SAVE_TRAINING_STATE_STEPS= \
        RESUME_TRAINING_STATE= \
        RESUME_FROM_CHECKPOINT="${warm_checkpoint}" \
        setsid bash "${TRAIN}" >>"${stage_log}" 2>&1 &
      ACTIVE_TRAIN_PID=$!
      ACTIVE_TRAIN_PGID="${ACTIVE_TRAIN_PID}"

      if wait "${ACTIVE_TRAIN_PID}"; then
        training_status=0
      else
        training_status=$?
      fi
      if (( training_status == 0 )); then
        if wait_for_active_training_group_exit; then
          clear_active_training
        else
          terminate_active_training "successful_trainer_left_live_processes"
          training_status=1
        fi
      elif active_training_group_exists; then
        terminate_active_training "trainer_parent_exited_status_${training_status}"
      else
        clear_active_training
      fi
    fi
    if (( training_status != 0 )); then
      printf '[%s] FAILED %s-noise full stage %s (<=%sf), status=%s\n' \
        "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
        "${frame_limit}" "${training_status}" \
        | tee -p -a "${stage_log}" "${stage_output}/FAILED_ATTEMPTS.log" >&2
      exit "${training_status}"
    fi
    grep -Fq \
      "Verified trainable parameters finite at step $(expected_steps_for_limit "${frame_limit}");" \
      "${stage_log}" \
      || die "Stage log lacks final trainable-parameter finiteness confirmation."
    if [[ "${FULL_MEMORY_PROFILE}" == zero2* ]]; then
      grep -Eq \
        "Optimizer parameters split into [1-9][0-9]* groups; max_numel=[1-9][0-9]*  configured_limit=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}[.]" \
        "${stage_log}" \
        || die "Stage log lacks the qualified ZeRO-2 optimizer-group confirmation."
    fi

    assert_dataset_unchanged
    final_checkpoint="$(select_final_checkpoint "${stage_output}" "${frame_limit}")"
    epoch_ledger="${stage_output}/epoch_sample_ledger_epoch_0000.json"
    require_nonempty_file "${stage_output}/training_args.json"
    require_nonempty_file "${stage_output}/csv_log/metrics.csv"
    validate_full_checkpoint "${noise_stage}" "${final_checkpoint}"
    "${PYTHON}" "${LEDGER_VALIDATOR}" \
      --ledger "${epoch_ledger}" \
      --frame-limit "${frame_limit}" \
      --metadata "${metadata_path}" \
      --data-seed 17 \
      --world-size 6

    if [[ -n "${warm_checkpoint}" ]]; then
      grep -Fq "Loaded checkpoint from ${warm_checkpoint}. 1095 keys are available." "${stage_log}" \
        || die "Warm-start log lacks the exact 1095-key full checkpoint confirmation."
    fi

    [[ ! -e "${stage_output}/final.safetensors" ]] \
      || die "Refusing to replace an existing final checkpoint link."
    final_checkpoint_sha256="$(sha256_file "${final_checkpoint}")"
    ln -s "$(basename "${final_checkpoint}")" "${stage_output}/final.safetensors"
    printf '%s  %s\n' \
      "${final_checkpoint_sha256}" "$(basename "${final_checkpoint}")" \
      >"${stage_output}/final.safetensors.sha256.tmp"
    mv -- \
      "${stage_output}/final.safetensors.sha256.tmp" \
      "${stage_output}/final.safetensors.sha256"

    completion_tmp="${stage_output}/.COMPLETED.tmp.$$"
    printf '%s\n' \
      "completion_version=1" \
      "completed_at_utc=$(date -u +%FT%TZ)" \
      "training_mode=full_weight" \
      "trainable_precision=bf16" \
      "noise_stage=${noise_stage}" \
      "curriculum_stage=${stage_number}" \
      "curriculum_max_frames=${frame_limit}" \
      "optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
      "optimizer_param_group_max_numel=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}" \
      "padding_duplicates=$(expected_padding_for_limit "${frame_limit}")" \
      "metadata_sha256=${metadata_sha256}" \
      "validation_metadata_sha256=${VALIDATION_METADATA_SHA256}" \
      "warm_start_checkpoint_sha256=${warm_checkpoint_sha256:-none}" \
      "final_checkpoint=$(basename "${final_checkpoint}")" \
      "final_checkpoint_sha256=${final_checkpoint_sha256}" \
      "complete_training_state=not_saved" \
      "provenance_sha256=$(sha256_file "${stage_contract}")" \
      >"${completion_tmp}"
    mv -- "${completion_tmp}" "${completion}"
    assert_finalized_stage "${noise_stage}" "${stage_output}"

    printf '[%s] completed %s-noise full stage %s (<=%sf); final=%s sha256=%s\n' \
      "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
      "${frame_limit}" "${final_checkpoint}" "${final_checkpoint_sha256}" \
      | tee -p -a "${stage_log}"
  done
done

assert_dataset_unchanged
printf '[%s] requested full curriculum completed: noise={%s}, stages={%s}\n' \
  "$(date -u +%FT%TZ)" "${RUN_NOISE_STAGES}" "${RUN_CURRICULUM_STAGES}"
