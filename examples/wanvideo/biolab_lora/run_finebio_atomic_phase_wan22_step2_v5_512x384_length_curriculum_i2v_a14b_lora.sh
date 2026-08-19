#!/usr/bin/env bash
set -euo pipefail

# Production launcher for the FineBio Step-2 v5 512x384 clip-length
# curriculum.  High- and low-noise experts are independent chains:
#
#   base Wan2.2 -> train <=121f -> LoRA warm start <=161f -> LoRA warm start <=337f
#
# Curriculum transitions load LoRA weights only.  Complete training-state
# resume is deliberately restricted to the same expert and curriculum stage.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
CURRICULUM_BUILDER="${REPO_ROOT}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_length_curriculum.py"
TRAIN="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml}"
DRY_RUN="${DRY_RUN:-0}"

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

expected_steps_for_limit() {
  case "$1" in
    121) printf '259\n' ;;
    161) printf '637\n' ;;
    337) printf '816\n' ;;
    *) die "Unsupported curriculum limit: $1" ;;
  esac
}

expected_padding_duplicates_for_limit() {
  case "$1" in
    121) printf '5\n' ;;
    161) printf '4\n' ;;
    337) printf '1\n' ;;
    *) die "Unsupported curriculum limit: $1" ;;
  esac
}

validate_lora_checkpoint() {
  local checkpoint="$1"
  require_nonempty_file "${checkpoint}"
  "${PYTHON}" -c '
import sys
from safetensors.torch import safe_open

path = sys.argv[1]
expected_rank = int(sys.argv[2])
expected_keys = int(sys.argv[3])
with safe_open(path, framework="pt", device="cpu") as handle:
    keys = list(handle.keys())
    if len(keys) != expected_keys:
        raise ValueError(
            f"{path}: expected {expected_keys} LoRA keys, found {len(keys)}"
        )
    counts = {"A": 0, "B": 0}
    for key in keys:
        tensor = handle.get_tensor(key)
        shape = tuple(tensor.shape)
        if ".lora_A." in key:
            counts["A"] += 1
            if len(shape) != 2 or shape[0] != expected_rank:
                raise ValueError(
                    f"{path}: {key} has shape {shape}, expected LoRA-A rank "
                    f"{expected_rank} on dimension 0"
                )
        elif ".lora_B." in key:
            counts["B"] += 1
            if len(shape) != 2 or shape[1] != expected_rank:
                raise ValueError(
                    f"{path}: {key} has shape {shape}, expected LoRA-B rank "
                    f"{expected_rank} on dimension 1"
                )
        else:
            raise ValueError(f"{path}: non-LoRA tensor key {key}")
    if counts != {"A": expected_keys // 2, "B": expected_keys // 2}:
        raise ValueError(f"{path}: asymmetric LoRA key counts {counts}")
print(f"validated_lora={path} keys={len(keys)} rank={expected_rank}")
' "${checkpoint}" "${LORA_RANK}" 800
}

validate_epoch_ledger() {
  local ledger="$1"
  local frame_limit="$2"
  local metadata_sha256="$3"
  local expected_steps
  local expected_padding_duplicates
  expected_steps="$(expected_steps_for_limit "${frame_limit}")"
  expected_padding_duplicates="$(
    expected_padding_duplicates_for_limit "${frame_limit}"
  )"
  require_nonempty_file "${ledger}"
  "${PYTHON}" -c '
import json
import sys

path = sys.argv[1]
frame_limit = int(sys.argv[2])
expected_metadata_sha256 = sys.argv[3]
expected_steps = int(sys.argv[4])
expected_padding = int(sys.argv[5])
expected_rows = expected_steps * 6 - expected_padding
with open(path, "r", encoding="utf-8") as handle:
    ledger = json.load(handle)
expected_scalars = {
    "sampler_policy": "online_frame_bucket_global_groups",
    "sampler_version": 1,
    "data_seed": 17,
    "epoch": 0,
    "world_size": 6,
    "num_metadata_samples": expected_rows,
    "num_global_samples": expected_steps * 6,
}
for key, expected in expected_scalars.items():
    actual = ledger.get(key)
    if actual != expected:
        raise ValueError(
            f"{path}: {key} expected {expected!r}, found {actual!r}"
        )
fingerprint = ledger.get("metadata_fingerprint", {})
if fingerprint.get("kind") != "metadata_file_sha256":
    raise ValueError(f"{path}: unexpected metadata fingerprint kind")
if fingerprint.get("sha256") != expected_metadata_sha256:
    raise ValueError(f"{path}: training metadata fingerprint drift")
expected_per_rank = {str(rank): expected_steps for rank in range(6)}
if ledger.get("per_rank_counts") != expected_per_rank:
    raise ValueError(
        f"{path}: expected per-rank counts {expected_per_rank}, "
        f"found {ledger.get('per_rank_counts')}"
    )
padding = ledger.get("padding_duplicates")
if not isinstance(padding, list) or len(padding) != expected_padding:
    raise ValueError(
        f"{path}: expected {expected_padding} padding duplicates, "
        f"found {0 if not isinstance(padding, list) else len(padding)}"
    )
duplicated_ids = ledger.get("duplicated_clip_ids")
if not isinstance(duplicated_ids, list) or len(duplicated_ids) != expected_padding:
    raise ValueError(f"{path}: duplicated_clip_ids count drift")
samples = ledger.get("samples")
if not isinstance(samples, list) or len(samples) != expected_steps * 6:
    raise ValueError(f"{path}: global sample ledger length drift")
for sample in samples:
    frames = sample.get("num_frames")
    if not isinstance(frames, int):
        raise ValueError(f"{path}: sample lacks integer num_frames")
    if frames > frame_limit or (frames - 1) % 4:
        raise ValueError(
            f"{path}: invalid {frames}-frame sample for <= {frame_limit} stage"
        )
print(
    f"validated_ledger={path} optimizer_steps={expected_steps} "
    f"padding_duplicates={expected_padding}"
)
' \
    "${ledger}" "${frame_limit}" "${metadata_sha256}" \
    "${expected_steps}" "${expected_padding_duplicates}"
}

stage_number_for_limit() {
  case "$1" in
    121) printf '1\n' ;;
    161) printf '2\n' ;;
    337) printf '3\n' ;;
    *) die "Unsupported curriculum limit: $1" ;;
  esac
}

metadata_for_limit() {
  case "$1" in
    121) printf '%s/metadata_train_le121.csv\n' "${CURRICULUM_ROOT}" ;;
    161) printf '%s/metadata_train_le161.csv\n' "${CURRICULUM_ROOT}" ;;
    337) printf '%s/metadata_train_le337.csv\n' "${CURRICULUM_ROOT}" ;;
    *) die "Unsupported curriculum limit: $1" ;;
  esac
}

previous_limit() {
  case "$1" in
    121) printf '\n' ;;
    161) printf '121\n' ;;
    337) printf '161\n' ;;
    *) die "Unsupported curriculum limit: $1" ;;
  esac
}

stage_output_for() {
  local noise_stage="$1"
  local frame_limit="$2"
  local stage_number
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  printf '%s/%s_noise/stage%s_le%sf\n' \
    "${OUTPUT_ROOT}" "${noise_stage}" "${stage_number}" "${frame_limit}"
}

stage_log_for() {
  local noise_stage="$1"
  local frame_limit="$2"
  local stage_number
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  printf '%s/logs/%s_noise_stage%s_le%sf.log\n' \
    "${RUN_ROOT}" "${noise_stage}" "${stage_number}" "${frame_limit}"
}

resume_variable_for() {
  local noise_stage="$1"
  local frame_limit="$2"
  printf '%s_%s_RESUME_TRAINING_STATE\n' \
    "${noise_stage^^}" "${frame_limit}"
}

read_stage_policy() {
  local frame_limit="$1"
  local stage_number
  local gc_name
  local offload_name
  local cutoff_name
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  gc_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING"
  offload_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING_OFFLOAD"
  cutoff_name="STAGE${stage_number}_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES"
  STAGE_GC="${!gc_name}"
  STAGE_OFFLOAD="${!offload_name}"
  STAGE_OFFLOAD_CUTOFF="${!cutoff_name}"
}

validate_stage_policy() {
  local frame_limit="$1"
  local stage_number
  local gc_name
  local offload_name
  local cutoff_name
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  gc_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING"
  offload_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING_OFFLOAD"
  cutoff_name="STAGE${stage_number}_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES"
  require_boolean "${gc_name}"
  require_boolean "${offload_name}"
  read_stage_policy "${frame_limit}"
  if [[ "${STAGE_OFFLOAD}" == "1" && "${STAGE_GC}" != "1" ]]; then
    die "${offload_name}=1 requires ${gc_name}=1."
  fi
  if [[ -n "${STAGE_OFFLOAD_CUTOFF}" ]]; then
    if [[ ! "${STAGE_OFFLOAD_CUTOFF}" =~ ^[1-9][0-9]*$ ]]; then
      die "${cutoff_name} must be empty or a positive integer; got ${STAGE_OFFLOAD_CUTOFF}."
    fi
    if [[ "${STAGE_GC}" != "1" || "${STAGE_OFFLOAD}" != "1" ]]; then
      die "${cutoff_name} requires both gradient checkpointing and its CPU offload."
    fi
    if (( (STAGE_OFFLOAD_CUTOFF - 1) % 4 != 0 )); then
      die "${cutoff_name} must satisfy 4n+1; got ${STAGE_OFFLOAD_CUTOFF}."
    fi
    if (( STAGE_OFFLOAD_CUTOFF > frame_limit )); then
      die "${cutoff_name}=${STAGE_OFFLOAD_CUTOFF} exceeds the stage ceiling ${frame_limit}."
    fi
  elif [[ "${STAGE_OFFLOAD}" == "1" ]]; then
    printf 'WARNING: stage <=%sf uses static activation-checkpoint CPU offload for every clip.\n' \
      "${frame_limit}" >&2
  fi
}

assert_finalized_stage() {
  local stage_output="$1"
  local completion="${stage_output}/COMPLETED"
  local final_link="${stage_output}/final.safetensors"
  local checksum_file="${stage_output}/final.safetensors.sha256"
  local expected_checksum
  local actual_checksum
  require_nonempty_file "${completion}"
  [[ -L "${final_link}" ]] || die "Missing final-checkpoint symlink: ${final_link}"
  require_nonempty_file "${final_link}"
  require_nonempty_file "${checksum_file}"
  expected_checksum="$(awk 'NR == 1 {print $1}' "${checksum_file}")"
  [[ "${expected_checksum}" =~ ^[0-9a-f]{64}$ ]] \
    || die "Invalid final checkpoint checksum in ${checksum_file}."
  actual_checksum="$(sha256_file "${final_link}")"
  [[ "${actual_checksum}" == "${expected_checksum}" ]] \
    || die "Final checkpoint checksum drift in ${stage_output}."
  validate_lora_checkpoint "${final_link}"
}

assert_dataset_unchanged() {
  local current
  current="$(sha256_file "${CURRICULUM_MANIFEST}")"
  [[ "${current}" == "${CURRICULUM_MANIFEST_SHA256}" ]] \
    || die "Curriculum manifest changed after preflight: ${CURRICULUM_MANIFEST}"
  current="$(sha256_file "${VALIDATION_METADATA}")"
  [[ "${current}" == "${VALIDATION_METADATA_SHA256}" ]] \
    || die "Fixed validation metadata changed after preflight: ${VALIDATION_METADATA}"
  current="$(sha256_file "${METADATA_121}")"
  [[ "${current}" == "${METADATA_121_SHA256}" ]] \
    || die "Stage <=121 metadata changed after preflight: ${METADATA_121}"
  current="$(sha256_file "${METADATA_161}")"
  [[ "${current}" == "${METADATA_161_SHA256}" ]] \
    || die "Stage <=161 metadata changed after preflight: ${METADATA_161}"
  current="$(sha256_file "${METADATA_337}")"
  [[ "${current}" == "${METADATA_337_SHA256}" ]] \
    || die "Stage <=337 metadata changed after preflight: ${METADATA_337}"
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
  local stage_number
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  read_stage_policy "${frame_limit}"
  printf '%s\n' \
    "contract_version=1" \
    "recipe=finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b" \
    "curriculum_version=curriculum_length_121_161_337_v1" \
    "curriculum_semantics=cumulative_le121_then_le161_then_le337" \
    "transition_semantics=lora_weights_only_between_curriculum_stages" \
    "resume_semantics=complete_training_state_within_same_noise_and_curriculum_stage_only" \
    "noise_stage=${noise_stage}" \
    "curriculum_stage=${stage_number}" \
    "curriculum_max_frames=${frame_limit}" \
    "expected_optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
    "expected_padding_duplicates=$(expected_padding_duplicates_for_limit "${frame_limit}")" \
    "dataset_root=${DATASET_ROOT}" \
    "curriculum_manifest=${CURRICULUM_MANIFEST}" \
    "curriculum_manifest_sha256=${CURRICULUM_MANIFEST_SHA256}" \
    "training_metadata=${metadata_path}" \
    "training_metadata_sha256=${metadata_sha256}" \
    "validation_metadata=${VALIDATION_METADATA}" \
    "validation_metadata_sha256=${VALIDATION_METADATA_SHA256}" \
    "validation_contract=fixed_48_rows_every_stage_epoch_end_only" \
    "width=${WIDTH}" \
    "height=${HEIGHT}" \
    "max_pixels=${MAX_PIXELS}" \
    "loader_num_frames=${NUM_FRAMES}" \
    "materialized_frame_policy=variable_length_4n_plus_1_no_temporal_padding" \
    "frame_bucketed_sampling=${FRAME_BUCKETED_SAMPLING}" \
    "dataset_num_workers=${DATASET_NUM_WORKERS}" \
    "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}" \
    "num_processes=${GPU_COUNT}" \
    "per_device_batch_size=${BATCH_SIZE}" \
    "gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS}" \
    "global_batch_size=${GLOBAL_BATCH_SIZE}" \
    "lora_rank=${LORA_RANK}" \
    "lora_alpha=${LORA_ALPHA}" \
    "lora_dropout=${LORA_DROPOUT}" \
    "lora_targets=${LORA_TARGET_MODULES}" \
    "learning_rate=${LEARNING_RATE}" \
    "weight_decay=${WEIGHT_DECAY}" \
    "scheduler=constant" \
    "num_epochs=${NUM_EPOCHS}" \
    "dataset_repeat=${DATASET_REPEAT}" \
    "train_seed=${TRAIN_SEED}" \
    "data_seed=${DATA_SEED}" \
    "gradient_checkpointing=${STAGE_GC}" \
    "gradient_checkpointing_cpu_offload=${STAGE_OFFLOAD}" \
    "gradient_checkpointing_cpu_offload_min_frames=${STAGE_OFFLOAD_CUTOFF:-none}" \
    "save_steps=${SAVE_STEPS}" \
    "save_training_state=${SAVE_TRAINING_STATE}" \
    "save_training_state_steps=${SAVE_TRAINING_STATE_STEPS}" \
    "inline_validation_disabled=${DISABLE_INLINE_VALIDATION}" \
    "validation_steps=${VALIDATION_STEPS}" \
    "validation_num_batches=${VALIDATION_NUM_BATCHES}" \
    "warm_start_checkpoint=${warm_checkpoint:-none}" \
    "warm_start_checkpoint_sha256=${warm_checkpoint_sha256:-none}" \
    "output_path=${stage_output}" \
    "stage_log=${stage_log}" \
    "accelerate_config=${ACCELERATE_CONFIG}" \
    "accelerate_config_sha256=${ACCELERATE_CONFIG_SHA256}" \
    "generic_trainer=${TRAIN}" \
    "generic_trainer_sha256=${TRAIN_SHA256}" \
    "curriculum_builder=${CURRICULUM_BUILDER}" \
    "curriculum_builder_sha256=${CURRICULUM_BUILDER_SHA256}" \
    "launcher=${BASH_SOURCE[0]}" \
    "launcher_sha256=${LAUNCHER_SHA256}" \
    "pytorch_cuda_alloc_conf=${PYTORCH_CUDA_ALLOC_CONF}" \
    "nccl_nvls_enable=${NCCL_NVLS_ENABLE}"
}

select_final_checkpoint() {
  local stage_output="$1"
  local frame_limit="$2"
  local expected_steps
  local checkpoint
  expected_steps="$(expected_steps_for_limit "${frame_limit}")"
  checkpoint="$(
    find "${stage_output}" -maxdepth 1 -type f \
      \( -name 'step-*.safetensors' -o -name 'epoch-*.safetensors' \) \
      -printf '%f\n' \
      | sort -V \
      | tail -n 1
  )"
  [[ -n "${checkpoint}" ]] \
    || die "Trainer returned successfully but wrote no final LoRA checkpoint in ${stage_output}."
  [[ "${checkpoint}" == "step-${expected_steps}.safetensors" ]] \
    || die "Expected final checkpoint step-${expected_steps}.safetensors for <=${frame_limit}f, found ${checkpoint}."
  printf '%s/%s\n' "${stage_output}" "${checkpoint}"
}

select_latest_training_state() {
  local stage_output="$1"
  local frame_limit="$2"
  local expected_steps
  local state_name
  expected_steps="$(expected_steps_for_limit "${frame_limit}")"
  state_name="$(
    find "${stage_output}" -mindepth 1 -maxdepth 1 -type d \
      -name 'training_state-step-*' -printf '%f\n' \
      | sort -V \
      | tail -n 1
  )"
  [[ -n "${state_name}" ]] \
    || die "Trainer returned successfully but wrote no complete training-state directory in ${stage_output}."
  [[ "${state_name}" == "training_state-step-${expected_steps}" ]] \
    || die "Expected final training state training_state-step-${expected_steps} for <=${frame_limit}f, found ${state_name}."
  require_nonempty_file "${stage_output}/${state_name}/manifest.json"
  require_nonempty_file "${stage_output}/${state_name}/lora.safetensors"
  require_nonempty_file "${stage_output}/${state_name}/optimizer_scheduler.pt"
  printf '%s/%s\n' "${stage_output}" "${state_name}"
}

DATASET_ROOT="${DATASET_ROOT:-}"
[[ -n "${DATASET_ROOT}" ]] \
  || die "DATASET_ROOT must point to the materialized FineBio Step-2 v5 512x384 dataset."
DATASET_ROOT="$(realpath -e "${DATASET_ROOT}")"
CURRICULUM_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"
CURRICULUM_MANIFEST="${CURRICULUM_ROOT}/CURRICULUM_MANIFEST.json"
METADATA_121="${CURRICULUM_ROOT}/metadata_train_le121.csv"
METADATA_161="${CURRICULUM_ROOT}/metadata_train_le161.csv"
METADATA_337="${CURRICULUM_ROOT}/metadata_train_le337.csv"
VALIDATION_METADATA="${CURRICULUM_ROOT}/metadata_validation_fixed48.csv"

WIDTH=512
HEIGHT=384
MAX_PIXELS=196608
NUM_FRAMES=337
BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=1
GLOBAL_BATCH_SIZE=6
LORA_RANK=128
LORA_ALPHA=128
LORA_DROPOUT=0.0
LORA_TARGET_MODULES="q,k,v,o,ffn.0,ffn.2"
LEARNING_RATE=1e-4
WEIGHT_DECAY=0.01
NUM_EPOCHS=1
DATASET_REPEAT=1
TRAIN_SEED=17
DATA_SEED=17
FRAME_BUCKETED_SAMPLING=1
DATASET_NUM_WORKERS=0
DISABLE_INLINE_VALIDATION=0
VALIDATION_STEPS=0
VALIDATION_NUM_BATCHES=8
SAVE_STEPS="${SAVE_STEPS:-1000000}"
SAVE_TRAINING_STATE=1
SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS:-250}"
ENABLE_CSV_LOG=1
ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG:-0}"
ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG:-0}"
ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG:-0}"

# Safe defaults from the prior 832x480 production policy.  A preflight probe
# may export the exact STAGE{1,2,3}_* names below to select a faster policy.
STAGE1_USE_GRADIENT_CHECKPOINTING="${STAGE1_USE_GRADIENT_CHECKPOINTING:-1}"
STAGE1_USE_GRADIENT_CHECKPOINTING_OFFLOAD="${STAGE1_USE_GRADIENT_CHECKPOINTING_OFFLOAD:-0}"
STAGE1_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${STAGE1_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES-}"
STAGE2_USE_GRADIENT_CHECKPOINTING="${STAGE2_USE_GRADIENT_CHECKPOINTING:-1}"
STAGE2_USE_GRADIENT_CHECKPOINTING_OFFLOAD="${STAGE2_USE_GRADIENT_CHECKPOINTING_OFFLOAD:-0}"
STAGE2_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${STAGE2_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES-}"
STAGE3_USE_GRADIENT_CHECKPOINTING="${STAGE3_USE_GRADIENT_CHECKPOINTING:-1}"
STAGE3_USE_GRADIENT_CHECKPOINTING_OFFLOAD="${STAGE3_USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"
STAGE3_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${STAGE3_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES-297}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
[[ "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+){5}$ ]] \
  || die "Production curriculum requires exactly six comma-separated GPU IDs; got ${CUDA_VISIBLE_DEVICES}."
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
GPU_COUNT="${#GPU_IDS[@]}"
declare -A SEEN_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  [[ -z "${SEEN_GPU_IDS[${gpu_id}]:-}" ]] \
    || die "CUDA_VISIBLE_DEVICES contains duplicate GPU ID ${gpu_id}."
  SEEN_GPU_IDS["${gpu_id}"]=1
done
(( GPU_COUNT == 6 )) || die "Production curriculum requires six GPU processes."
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
    *) die "RUN_NOISE_STAGES may contain only high and low; got ${noise_stage}." ;;
  esac
  [[ -z "${SEEN_NOISE_STAGES[${noise_stage}]:-}" ]] \
    || die "RUN_NOISE_STAGES contains duplicate stage ${noise_stage}."
  SEEN_NOISE_STAGES["${noise_stage}"]=1
done

declare -A SEEN_CURRICULUM_STAGES=()
last_stage_number=0
for frame_limit in ${RUN_CURRICULUM_STAGES}; do
  stage_number="$(stage_number_for_limit "${frame_limit}")"
  (( stage_number > last_stage_number )) \
    || die "RUN_CURRICULUM_STAGES must be a duplicate-free ascending subset of '121 161 337'."
  SEEN_CURRICULUM_STAGES["${frame_limit}"]=1
  last_stage_number="${stage_number}"
done

for required_path in \
  "${PYTHON}" "${CURRICULUM_BUILDER}" "${TRAIN}" "${ACCELERATE_CONFIG}"; do
  [[ -e "${required_path}" ]] || die "Missing required launcher dependency: ${required_path}"
done
[[ -x "${PYTHON}" ]] || die "Python environment is not executable: ${PYTHON}"
command -v flock >/dev/null 2>&1 || die "flock is required for production launch locking."
command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required for immutable provenance."
command -v realpath >/dev/null 2>&1 || die "realpath is required for resume containment checks."

for boolean_name in \
  DRY_RUN ENABLE_TENSORBOARD_LOG ENABLE_SWANLAB_LOG ENABLE_WANDB_LOG; do
  require_boolean "${boolean_name}"
done
for positive_name in SAVE_STEPS SAVE_TRAINING_STATE_STEPS; do
  require_positive_integer "${positive_name}"
done
for frame_limit in 121 161 337; do
  validate_stage_policy "${frame_limit}"
done

if [[ -n "${RESUME_TRAINING_STATE:-}" ]]; then
  die "Do not set global RESUME_TRAINING_STATE; use HIGH_121_RESUME_TRAINING_STATE through LOW_337_RESUME_TRAINING_STATE."
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1}"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
RUN_ROOT="$(realpath -m "${RUN_ROOT}")"
[[ "${OUTPUT_ROOT}" != "${RUN_ROOT}" ]] \
  || die "OUTPUT_ROOT and RUN_ROOT must be distinct."
[[ "${OUTPUT_ROOT}" != "${REPO_ROOT}" && "${RUN_ROOT}" != "${REPO_ROOT}" ]] \
  || die "OUTPUT_ROOT and RUN_ROOT must not equal the repository root."
[[ "${OUTPUT_ROOT}" != "${DATASET_ROOT}" && "${RUN_ROOT}" != "${DATASET_ROOT}" ]] \
  || die "OUTPUT_ROOT and RUN_ROOT must not equal DATASET_ROOT."

export PYTHONHASHSEED="${TRAIN_SEED}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_NVLS_ENABLE=0

"${PYTHON}" "${CURRICULUM_BUILDER}" \
  --action verify \
  --dataset-root "${DATASET_ROOT}"

for required_file in \
  "${CURRICULUM_MANIFEST}" \
  "${METADATA_121}" \
  "${METADATA_161}" \
  "${METADATA_337}" \
  "${VALIDATION_METADATA}"; do
  require_nonempty_file "${required_file}"
done

CURRICULUM_MANIFEST_SHA256="$(sha256_file "${CURRICULUM_MANIFEST}")"
METADATA_121_SHA256="$(sha256_file "${METADATA_121}")"
METADATA_161_SHA256="$(sha256_file "${METADATA_161}")"
METADATA_337_SHA256="$(sha256_file "${METADATA_337}")"
VALIDATION_METADATA_SHA256="$(sha256_file "${VALIDATION_METADATA}")"
ACCELERATE_CONFIG_SHA256="$(sha256_file "${ACCELERATE_CONFIG}")"
TRAIN_SHA256="$(sha256_file "${TRAIN}")"
CURRICULUM_BUILDER_SHA256="$(sha256_file "${CURRICULUM_BUILDER}")"
LAUNCHER_SHA256="$(sha256_file "${BASH_SOURCE[0]}")"

printf '%s\n' \
  "Wan2.2 I2V A14B FineBio Step-2 v5 512x384 length curriculum" \
  "dataset=${DATASET_ROOT}" \
  "curriculum=${CURRICULUM_ROOT}" \
  "curriculum_manifest_sha256=${CURRICULUM_MANIFEST_SHA256}" \
  "chain=base -> cumulative<=121f -> weights-only warm start cumulative<=161f -> weights-only warm start cumulative<=337f" \
  "high_low_chains=independent" \
  "materialized_resolution=${WIDTH}x${HEIGHT} loader_num_frames=${NUM_FRAMES} frame_bucketed_sampling=${FRAME_BUCKETED_SAMPLING}" \
  "gpus=${CUDA_VISIBLE_DEVICES} processes=${GPU_COUNT} per_device_batch=${BATCH_SIZE} accumulation=${GRADIENT_ACCUMULATION_STEPS} global_batch=${GLOBAL_BATCH_SIZE}" \
  "rank=${LORA_RANK} alpha=${LORA_ALPHA} targets=${LORA_TARGET_MODULES}" \
  "optimizer=AdamW learning_rate=${LEARNING_RATE} weight_decay=${WEIGHT_DECAY} scheduler=constant" \
  "epochs_per_stage=${NUM_EPOCHS} repeat=${DATASET_REPEAT} workers=${DATASET_NUM_WORKERS} train_seed=${TRAIN_SEED} data_seed=${DATA_SEED}" \
  "validation=fixed48 every stage, epoch-end only, ${VALIDATION_NUM_BATCHES} batches per rank" \
  "noise_stages=${RUN_NOISE_STAGES}" \
  "curriculum_stages=${RUN_CURRICULUM_STAGES}" \
  "output_root=${OUTPUT_ROOT}" \
  "run_root=${RUN_ROOT}" \
  "same_stage_resume_vars=HIGH_121_RESUME_TRAINING_STATE,HIGH_161_RESUME_TRAINING_STATE,HIGH_337_RESUME_TRAINING_STATE,LOW_121_RESUME_TRAINING_STATE,LOW_161_RESUME_TRAINING_STATE,LOW_337_RESUME_TRAINING_STATE"

if [[ "${DRY_RUN}" == "1" ]]; then
  for noise_stage in ${RUN_NOISE_STAGES}; do
    for frame_limit in ${RUN_CURRICULUM_STAGES}; do
      stage_number="$(stage_number_for_limit "${frame_limit}")"
      metadata_path="$(metadata_for_limit "${frame_limit}")"
      stage_output="$(stage_output_for "${noise_stage}" "${frame_limit}")"
      stage_log="$(stage_log_for "${noise_stage}" "${frame_limit}")"
      resume_variable="$(resume_variable_for "${noise_stage}" "${frame_limit}")"
      read_stage_policy "${frame_limit}"
      previous="$(previous_limit "${frame_limit}")"
      if [[ -n "${previous}" ]]; then
        warm_checkpoint="$(stage_output_for "${noise_stage}" "${previous}")/final.safetensors"
      else
        warm_checkpoint="none (base Wan2.2 expert)"
      fi
      printf '%s\n' \
        "dry_run_stage=${noise_stage}:stage${stage_number}:le${frame_limit}" \
        "  metadata=${metadata_path}" \
        "  validation=${VALIDATION_METADATA}" \
        "  warm_start=${warm_checkpoint}" \
        "  same_stage_resume_var=${resume_variable}" \
        "  memory_policy=gc${STAGE_GC}_offload${STAGE_OFFLOAD}_cutoff${STAGE_OFFLOAD_CUTOFF:-none}" \
        "  expected_optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
        "  expected_padding_duplicates=$(expected_padding_duplicates_for_limit "${frame_limit}")" \
        "  output=${stage_output}" \
        "  log=${stage_log}"
    done
  done
  printf 'dry_run=complete; no output, log, lock, provenance, or training artifact was created.\n'
  exit 0
fi

mkdir -p "${RUN_ROOT}/logs"
exec 9>"${RUN_ROOT}/.launch.lock"
if ! flock -n 9; then
  die "Another production launch holds ${RUN_ROOT}/.launch.lock."
fi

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
    resume_variable="$(resume_variable_for "${noise_stage}" "${frame_limit}")"
    stage_resume="${!resume_variable:-}"
    previous="$(previous_limit "${frame_limit}")"
    warm_checkpoint=""
    warm_checkpoint_sha256=""

    if [[ -n "${previous}" ]]; then
      previous_output="$(stage_output_for "${noise_stage}" "${previous}")"
      assert_finalized_stage "${previous_output}"
      warm_checkpoint="${previous_output}/final.safetensors"
      warm_checkpoint_sha256="$(sha256_file "${warm_checkpoint}")"
    fi

    if [[ -n "${stage_resume}" ]]; then
      [[ -d "${stage_output}" ]] \
        || die "${resume_variable} was set but its stage output does not exist: ${stage_output}"
      [[ ! -e "${completion}" ]] \
        || die "Stage is already complete and cannot be resumed: ${stage_output}"
      require_nonempty_file "${stage_contract}"
      require_nonempty_file "${stage_log}"
      stage_resume="$(realpath -e "${stage_resume}")"
      stage_output_real="$(realpath -e "${stage_output}")"
      [[ "$(dirname "${stage_resume}")" == "${stage_output_real}" ]] \
        || die "${resume_variable} must name a direct training_state-step-* child of ${stage_output_real}; cross-stage resume is forbidden."
      [[ "$(basename "${stage_resume}")" =~ ^training_state-step-[1-9][0-9]*$ ]] \
        || die "${resume_variable} does not name a training_state-step-* directory."
      require_nonempty_file "${stage_resume}/manifest.json"
      require_nonempty_file "${stage_resume}/lora.safetensors"
      require_nonempty_file "${stage_resume}/optimizer_scheduler.pt"
      for rank_id in 0 1 2 3 4 5; do
        require_nonempty_file "${stage_resume}/rank_state_${rank_id}.pt"
      done
      temporary_contract="$(mktemp "${RUN_ROOT}/.stage-contract.XXXXXX")"
      write_stage_contract \
        "${noise_stage}" "${frame_limit}" "${metadata_path}" \
        "${metadata_sha256}" "${stage_output}" "${stage_log}" \
        "${warm_checkpoint}" "${warm_checkpoint_sha256}" \
        >"${temporary_contract}"
      if ! cmp -s "${stage_contract}" "${temporary_contract}"; then
        diff -u "${stage_contract}" "${temporary_contract}" >&2 || true
        rm -f -- "${temporary_contract}"
        die "Same-stage resume contract drift for ${stage_output}."
      fi
      rm -f -- "${temporary_contract}"
      launch_mode="same-stage complete-state resume"
    else
      if [[ -d "${stage_output}" ]] \
        && find "${stage_output}" -mindepth 1 -print -quit | grep -q .; then
        die "Refusing non-empty stage output without ${resume_variable}: ${stage_output}"
      fi
      if [[ -e "${stage_log}" ]]; then
        die "Refusing existing stage log without ${resume_variable}: ${stage_log}"
      fi
      mkdir -p "${stage_output}"
      temporary_contract="${stage_output}/.PROVENANCE.txt.tmp.$$"
      write_stage_contract \
        "${noise_stage}" "${frame_limit}" "${metadata_path}" \
        "${metadata_sha256}" "${stage_output}" "${stage_log}" \
        "${warm_checkpoint}" "${warm_checkpoint_sha256}" \
        >"${temporary_contract}"
      mv -- "${temporary_contract}" "${stage_contract}"
      launch_mode="fresh stage"
    fi

    read_stage_policy "${frame_limit}"
    printf '[%s] starting %s-noise curriculum stage %s (<=%sf); mode=%s\n' \
      "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
      "${frame_limit}" "${launch_mode}" | tee -a "${stage_log}"
    printf '[%s] metadata_sha256=%s warm_start_sha256=%s resume_state=%s\n' \
      "$(date -u +%FT%TZ)" "${metadata_sha256}" \
      "${warm_checkpoint_sha256:-none}" "${stage_resume:-none}" \
      | tee -a "${stage_log}"

    trainer_extra_args=()
    if [[ -n "${warm_checkpoint}" && -z "${stage_resume}" ]]; then
      trainer_extra_args+=(--lora_checkpoint "${warm_checkpoint}")
    fi

    if WAN_NOISE_STAGE="${noise_stage}" \
      DATASET_ROOT="${DATASET_ROOT}" \
      METADATA_PATH="${metadata_path}" \
      VALIDATION_METADATA_PATH="${VALIDATION_METADATA}" \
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
      VALIDATION_STEPS="${VALIDATION_STEPS}" \
      VALIDATION_NUM_BATCHES="${VALIDATION_NUM_BATCHES}" \
      SAVE_STEPS="${SAVE_STEPS}" \
      SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS}" \
      DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS}" \
      USE_GRADIENT_CHECKPOINTING="${STAGE_GC}" \
      USE_GRADIENT_CHECKPOINTING_OFFLOAD="${STAGE_OFFLOAD}" \
      GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${STAGE_OFFLOAD_CUTOFF}" \
      ENABLE_CSV_LOG="${ENABLE_CSV_LOG}" \
      ENABLE_TENSORBOARD_LOG="${ENABLE_TENSORBOARD_LOG}" \
      ENABLE_SWANLAB_LOG="${ENABLE_SWANLAB_LOG}" \
      ENABLE_WANDB_LOG="${ENABLE_WANDB_LOG}" \
      SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE}" \
      RESUME_TRAINING_STATE="${stage_resume}" \
      bash "${TRAIN}" "${trainer_extra_args[@]}" 2>&1 | tee -a "${stage_log}"; then
      :
    else
      training_status=$?
      printf '[%s] FAILED %s-noise curriculum stage %s (<=%sf), status=%s\n' \
        "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
        "${frame_limit}" "${training_status}" \
        | tee -a "${stage_log}" "${stage_output}/FAILED_ATTEMPTS.log" >&2
      exit "${training_status}"
    fi

    assert_dataset_unchanged
    final_checkpoint="$(select_final_checkpoint "${stage_output}" "${frame_limit}")"
    latest_training_state="$(select_latest_training_state "${stage_output}" "${frame_limit}")"
    epoch_ledger="${stage_output}/epoch_sample_ledger_epoch_0000.json"
    require_nonempty_file "${stage_output}/training_args.json"
    require_nonempty_file "${stage_output}/csv_log/metrics.csv"
    validate_lora_checkpoint "${final_checkpoint}"
    validate_epoch_ledger "${epoch_ledger}" "${frame_limit}" "${metadata_sha256}"
    if [[ -n "${warm_checkpoint}" ]]; then
      grep -Fq 'LoRA checkpoint loaded. Total 800 keys' "${stage_log}" \
        || die "Warm-start stage log lacks the exact 800-key load confirmation: ${stage_log}"
      if grep -Fq 'Warning, LoRA key mismatch!' "${stage_log}"; then
        die "Warm-start stage logged a LoRA key mismatch: ${stage_log}"
      fi
    fi
    [[ ! -e "${stage_output}/final.safetensors" ]] \
      || die "Refusing to replace existing final checkpoint link in ${stage_output}."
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
      "noise_stage=${noise_stage}" \
      "curriculum_stage=${stage_number}" \
      "curriculum_max_frames=${frame_limit}" \
      "optimizer_steps=$(expected_steps_for_limit "${frame_limit}")" \
      "padding_duplicates=$(expected_padding_duplicates_for_limit "${frame_limit}")" \
      "metadata_sha256=${metadata_sha256}" \
      "validation_metadata_sha256=${VALIDATION_METADATA_SHA256}" \
      "warm_start_checkpoint_sha256=${warm_checkpoint_sha256:-none}" \
      "final_checkpoint=$(basename "${final_checkpoint}")" \
      "final_checkpoint_sha256=${final_checkpoint_sha256}" \
      "latest_training_state=$(basename "${latest_training_state}")" \
      "provenance_sha256=$(sha256_file "${stage_contract}")" \
      >"${completion_tmp}"
    mv -- "${completion_tmp}" "${completion}"
    assert_finalized_stage "${stage_output}"
    printf '[%s] completed %s-noise curriculum stage %s (<=%sf); final=%s sha256=%s\n' \
      "$(date -u +%FT%TZ)" "${noise_stage}" "${stage_number}" \
      "${frame_limit}" "${final_checkpoint}" "${final_checkpoint_sha256}" \
      | tee -a "${stage_log}"
  done
done

assert_dataset_unchanged
printf '[%s] requested curriculum launch completed successfully: noise={%s}, stages={%s}\n' \
  "$(date -u +%FT%TZ)" "${RUN_NOISE_STAGES}" "${RUN_CURRICULUM_STAGES}"
