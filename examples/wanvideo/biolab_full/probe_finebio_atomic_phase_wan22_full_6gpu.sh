#!/usr/bin/env bash
set -Eeuo pipefail

# Bounded six-GPU memory/throughput probe for FineBio Wan2.2 I2V-A14B
# full-weight training. This calls train_wan22_i2v_a14b_full.sh; it does not
# modify or replace any LoRA launcher.
#
# Safety and usage:
#   # Inspect the exact launch command. This is the default and touches no GPU.
#   DRY_RUN=1 bash \
#     examples/wanvideo/biolab_full/probe_finebio_atomic_phase_wan22_full_6gpu.sh
#
#   # Run the default six-optimizer-step <=121f ZeRO-3 probe.
#   DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash \
#     examples/wanvideo/biolab_full/probe_finebio_atomic_phase_wan22_full_6gpu.sh
#
#   # Probe the longest curriculum bucket with CPU-offloaded ZeRO-3.
#   DRY_RUN=0 FULL_MEMORY_PROFILE=zero3_cpu_offload FRAME_LIMIT=337 \
#     WAN_NOISE_STAGE=high PROBE_STEPS=2 bash \
#     examples/wanvideo/biolab_full/probe_finebio_atomic_phase_wan22_full_6gpu.sh
#
#   # Repeat a probe while qualifying the final gathered full checkpoint.
#   DRY_RUN=0 FORCE_FINAL_GATHERED_CHECKPOINT=1 bash \
#     examples/wanvideo/biolab_full/probe_finebio_atomic_phase_wan22_full_6gpu.sh
#
# Main overrides:
#   FULL_MEMORY_PROFILE=zero2|zero2_cpu_offload|zero3|zero3_cpu_offload
#   WAN_NOISE_STAGE=high|low
#   FRAME_LIMIT=121|161|337              (333 is accepted as a 337 alias)
#   PROBE_STEPS=6                        (positive; six samples per step)
#   OUTPUT_ROOT=/fresh/probe/run         (outer artifact root)
#   OUTPUT_PATH=${OUTPUT_ROOT}/model     (must remain below OUTPUT_ROOT)
#   LOG_ROOT=${OUTPUT_ROOT}/logs         (must remain below OUTPUT_ROOT and
#                                         separate from OUTPUT_PATH)
#   FP8_FROZEN_MODELS=0|1                (only frozen T5/VAE; DiT stays BF16)
#   ALLOW_UNVERIFIED_FP8_WITH_ZERO3=0|1  (required acknowledgement for FP8)
#   FORCE_FINAL_GATHERED_CHECKPOINT=0|1  (default 0; 1 opts into a gathered
#                                         BF16 DiT checkpoint qualification)
#   RESUME_FROM_CHECKPOINT=/path          (optional strict weights-only warm-start)
#
# Normal memory/throughput probes set DISABLE_MODEL_SAVE=1 and therefore write
# no model checkpoint. FORCE_FINAL_GATHERED_CHECKPOINT=1 sets it back to 0,
# schedules the gather on the final requested step, and validates the resulting
# 1,095-tensor BF16 DiT checkpoint. Complete optimizer/RNG training-state save
# and resume remain forbidden because that format is not ZeRO-safe.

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
  [[ "${value}" == "0" || "${value}" == "1" ]] \
    || die "${name} must be 0 or 1; got ${value}."
}

require_positive_integer() {
  local name="$1"
  local value="${!name}"
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] \
    || die "${name} must be a positive integer; got ${value}."
}

require_nonnegative_integer() {
  local name="$1"
  local value="${!name}"
  [[ "${value}" =~ ^[0-9]+$ ]] \
    || die "${name} must be a non-negative integer; got ${value}."
}

path_is_below() {
  local child="$1"
  local parent="$2"
  [[ "${child}" == "${parent}/"* ]]
}

DRY_RUN="${DRY_RUN:-1}"
FULL_MEMORY_PROFILE="${FULL_MEMORY_PROFILE:-zero3}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
FRAME_LIMIT="${FRAME_LIMIT:-121}"
PROBE_STEPS="${PROBE_STEPS:-6}"
FP8_FROZEN_MODELS="${FP8_FROZEN_MODELS:-0}"
ALLOW_UNVERIFIED_FP8_WITH_ZERO3="${ALLOW_UNVERIFIED_FP8_WITH_ZERO3:-0}"
FORCE_FINAL_GATHERED_CHECKPOINT="${FORCE_FINAL_GATHERED_CHECKPOINT:-0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
RESET_NVIDIA_SMI_PEAKS="${RESET_NVIDIA_SMI_PEAKS:-1}"
MAX_INITIAL_GPU_MEMORY_MIB="${MAX_INITIAL_GPU_MEMORY_MIB:-4096}"
MAX_INITIAL_GPU_UTILIZATION_PCT="${MAX_INITIAL_GPU_UTILIZATION_PCT:-10}"
HEADROOM_GATE_MIB="${HEADROOM_GATE_MIB:-10240}"
MONITOR_INTERVAL_SECONDS="${MONITOR_INTERVAL_SECONDS:-0.5}"
GPU_RELEASE_TIMEOUT_SECONDS="${GPU_RELEASE_TIMEOUT_SECONDS:-120}"
if [[ "${FORCE_FINAL_GATHERED_CHECKPOINT}" == "1" ]]; then
  DEFAULT_MIN_FREE_DISK_GIB=40
else
  DEFAULT_MIN_FREE_DISK_GIB=5
fi
MIN_FREE_DISK_GIB="${MIN_FREE_DISK_GIB:-${DEFAULT_MIN_FREE_DISK_GIB}}"

TRAIN_SEED="${TRAIN_SEED:-17}"
DATA_SEED="${DATA_SEED:-17}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"

DEFAULT_DATASET_ROOT="/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
DATASET_ROOT="${DATASET_ROOT:-${DEFAULT_DATASET_ROOT}}"
CURRICULUM_DIR_NAME="${CURRICULUM_DIR_NAME:-curriculum_length_121_161_337_v1}"

DEFAULT_OUTPUT_BASE="/workspace/yifu/job_logs/finebio_full_6gpu_probes"
PROBE_RUN_ID="${PROBE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_BASE="${OUTPUT_BASE:-${DEFAULT_OUTPUT_BASE}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${OUTPUT_BASE}/${PROBE_RUN_ID}}"
OUTPUT_PATH="${OUTPUT_PATH:-${OUTPUT_ROOT}/model}"
LOG_ROOT="${LOG_ROOT:-${OUTPUT_ROOT}/logs}"

FULL_LAUNCHER="${REPO_ROOT}/examples/wanvideo/biolab_full/train_wan22_i2v_a14b_full.sh"
FULL_CHECKPOINT_VALIDATOR="${REPO_ROOT}/examples/wanvideo/biolab_full/validate_wan_a14b_full_checkpoint.py"

(( $# == 0 )) || die "This harness accepts configuration through environment variables only."

for boolean_name in \
  DRY_RUN FP8_FROZEN_MODELS ALLOW_UNVERIFIED_FP8_WITH_ZERO3 \
  FORCE_FINAL_GATHERED_CHECKPOINT ALLOW_BUSY_GPUS \
  RESET_NVIDIA_SMI_PEAKS; do
  require_boolean "${boolean_name}"
done
for positive_name in \
  PROBE_STEPS MAX_INITIAL_GPU_MEMORY_MIB HEADROOM_GATE_MIB \
  GPU_RELEASE_TIMEOUT_SECONDS MIN_FREE_DISK_GIB; do
  require_positive_integer "${positive_name}"
done
for nonnegative_name in \
  MAX_INITIAL_GPU_UTILIZATION_PCT TRAIN_SEED DATA_SEED; do
  require_nonnegative_integer "${nonnegative_name}"
done
(( MAX_INITIAL_GPU_UTILIZATION_PCT <= 100 )) \
  || die "MAX_INITIAL_GPU_UTILIZATION_PCT must be in 0..100."
[[ "${MONITOR_INTERVAL_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
  && [[ "${MONITOR_INTERVAL_SECONDS}" != "0" ]] \
  && [[ "${MONITOR_INTERVAL_SECONDS}" != "0.0" ]] \
  || die "MONITOR_INTERVAL_SECONDS must be a positive number."
[[ "${PROBE_RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
  || die "PROBE_RUN_ID contains unsafe path characters: ${PROBE_RUN_ID}"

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

case "${WAN_NOISE_STAGE}" in
  high|high_noise) WAN_NOISE_STAGE="high" ;;
  low|low_noise) WAN_NOISE_STAGE="low" ;;
  *) die "WAN_NOISE_STAGE must be high or low." ;;
esac

case "${FRAME_LIMIT}" in
  121)
    PROBE_METADATA_NAME="metadata_probe_121.csv"
    PROBE_MAX_FRAMES=121
    PROBE_EXACT_FRAMES=1
    ;;
  161)
    PROBE_METADATA_NAME="metadata_probe_161.csv"
    PROBE_MAX_FRAMES=161
    PROBE_EXACT_FRAMES=1
    ;;
  333|337)
    FRAME_LIMIT=337
    PROBE_METADATA_NAME="metadata_probe_333.csv"
    PROBE_MAX_FRAMES=333
    PROBE_EXACT_FRAMES=0
    ;;
  *)
    die "FRAME_LIMIT must be 121, 161, or 337 (333 is an alias for 337)."
    ;;
esac

if [[ "${FP8_FROZEN_MODELS}" == "1" \
   && "${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" != "1" ]]; then
  die "FP8_FROZEN_MODELS=1 requires ALLOW_UNVERIFIED_FP8_WITH_ZERO3=1."
fi
if [[ -n "${SAVE_TRAINING_STATE_STEPS:-}" \
   || -n "${RESUME_TRAINING_STATE:-}" \
   || "${SAVE_TRAINING_STATE:-0}" != "0" ]]; then
  die "Complete training-state save/resume is forbidden for full-weight ZeRO probes."
fi

[[ "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+){5}$ ]] \
  || die "The probe requires exactly six comma-separated GPU IDs."
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
declare -A SELECTED_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  [[ -z "${SELECTED_GPU_IDS[${gpu_id}]:-}" ]] \
    || die "CUDA_VISIBLE_DEVICES contains duplicate GPU ID ${gpu_id}."
  SELECTED_GPU_IDS["${gpu_id}"]=1
done

[[ -d "${DATASET_ROOT}" ]] || die "Missing DATASET_ROOT: ${DATASET_ROOT}"
DATASET_ROOT="$(realpath -e "${DATASET_ROOT}")"
CURRICULUM_ROOT="${DATASET_ROOT}/${CURRICULUM_DIR_NAME}"
PROBE_METADATA="${CURRICULUM_ROOT}/${PROBE_METADATA_NAME}"
[[ -s "${PROBE_METADATA}" ]] || die "Missing probe metadata: ${PROBE_METADATA}"
[[ -f "${FULL_LAUNCHER}" ]] || die "Missing full-weight launcher: ${FULL_LAUNCHER}"
[[ -f "${FULL_CHECKPOINT_VALIDATOR}" ]] \
  || die "Missing full-checkpoint validator: ${FULL_CHECKPOINT_VALIDATOR}"
[[ -f "${ACCELERATE_CONFIG}" ]] \
  || die "Missing Accelerate config: ${ACCELERATE_CONFIG}"

biolab_activate_env
PYTHON="${PYTHON:-${BIOLAB_PYTHON}}"
[[ -x "${PYTHON}" ]] || die "Python environment is not executable: ${PYTHON}"

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
MODEL_DIR="${MODEL_BASE}/${MODEL_ID}"
BASE_INDEX="${MODEL_DIR}/${WAN_NOISE_STAGE}_noise_model/diffusion_pytorch_model.safetensors.index.json"
[[ -s "${BASE_INDEX}" ]] || die "Missing selected expert index: ${BASE_INDEX}"
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  [[ -s "${RESUME_FROM_CHECKPOINT}" ]] \
    || die "Missing warm-start checkpoint: ${RESUME_FROM_CHECKPOINT}"
  RESUME_FROM_CHECKPOINT="$(realpath -e "${RESUME_FROM_CHECKPOINT}")"
  "${PYTHON}" "${FULL_CHECKPOINT_VALIDATOR}" \
    --checkpoint "${RESUME_FROM_CHECKPOINT}" --base-index "${BASE_INDEX}"
fi

OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
OUTPUT_PATH="$(realpath -m "${OUTPUT_PATH}")"
LOG_ROOT="$(realpath -m "${LOG_ROOT}")"
[[ "${OUTPUT_ROOT}" != "/" && "${OUTPUT_ROOT}" != "${REPO_ROOT}" \
   && "${OUTPUT_ROOT}" != "${DATASET_ROOT}" ]] \
  || die "OUTPUT_ROOT resolves to an unsafe root."
path_is_below "${OUTPUT_PATH}" "${OUTPUT_ROOT}" \
  || die "OUTPUT_PATH must remain below OUTPUT_ROOT."
path_is_below "${LOG_ROOT}" "${OUTPUT_ROOT}" \
  || die "LOG_ROOT must remain below OUTPUT_ROOT."
if [[ "${OUTPUT_PATH}" == "${LOG_ROOT}" \
   || "${OUTPUT_PATH}" == "${LOG_ROOT}/"* \
   || "${LOG_ROOT}" == "${OUTPUT_PATH}/"* ]]; then
  die "OUTPUT_PATH and LOG_ROOT must be isolated, non-overlapping trees."
fi
[[ ! -e "${OUTPUT_ROOT}" ]] \
  || die "Refusing to reuse existing OUTPUT_ROOT: ${OUTPUT_ROOT}"

validate_source_metadata() {
  "${PYTHON}" - \
    "${DATASET_ROOT}" "${PROBE_METADATA}" "${PROBE_MAX_FRAMES}" \
    "${PROBE_EXACT_FRAMES}" <<'PY'
import csv
import pathlib
import sys

dataset_root = pathlib.Path(sys.argv[1]).resolve()
metadata_path = pathlib.Path(sys.argv[2]).resolve()
expected_max = int(sys.argv[3])
exact = bool(int(sys.argv[4]))
required = {
    "video", "input_image", "clip_id", "num_frames", "processed_fps",
    "output_width", "output_height",
}
with metadata_path.open(newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    fields = reader.fieldnames or []
    missing = sorted(required.difference(fields))
    if missing:
        raise ValueError(f"{metadata_path}: missing columns {missing}")
    rows = list(reader)
if len(rows) != 12:
    raise ValueError(f"{metadata_path}: expected 12 probe rows, got {len(rows)}")
if len({row["clip_id"] for row in rows}) != 12:
    raise ValueError(f"{metadata_path}: clip_id values must be unique")
if len({row["video"] for row in rows}) != 12:
    raise ValueError(f"{metadata_path}: video values must be unique")

frames = []
for row in rows:
    num_frames = int(row["num_frames"])
    frames.append(num_frames)
    if num_frames <= 0 or (num_frames - 1) % 4:
        raise ValueError(f"invalid 4n+1 frame count for {row['clip_id']}")
    if num_frames > expected_max or (exact and num_frames != expected_max):
        raise ValueError(f"unexpected frame count for {row['clip_id']}: {num_frames}")
    if (int(row["output_width"]), int(row["output_height"])) != (512, 384):
        raise ValueError(f"non-512x384 row: {row['clip_id']}")
    if abs(float(row["processed_fps"]) - 16.0) > 1e-9:
        raise ValueError(f"non-16-FPS row: {row['clip_id']}")
    for key in ("video", "input_image"):
        relative = pathlib.Path(row[key])
        if relative.is_absolute():
            raise ValueError(f"{key} must be dataset-relative: {row[key]}")
        resolved = (dataset_root / relative).resolve()
        try:
            resolved.relative_to(dataset_root)
        except ValueError as error:
            raise ValueError(f"{key} escapes DATASET_ROOT: {row[key]}") from error
        if not resolved.is_file():
            raise ValueError(f"missing {key}: {resolved}")
if max(frames) != expected_max:
    raise ValueError(f"probe maximum is {max(frames)}, expected {expected_max}")
print(
    f"validated_probe_metadata={metadata_path} rows={len(rows)} "
    f"min_frames={min(frames)} max_frames={max(frames)}"
)
PY
}

make_bounded_metadata() {
  local destination="$1"
  "${PYTHON}" - \
    "${PROBE_METADATA}" "${destination}" "${PROBE_STEPS}" \
    "${PROBE_MAX_FRAMES}" <<'PY'
import csv
import pathlib
import sys

source = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sys.argv[2])
steps = int(sys.argv[3])
expected_max = int(sys.argv[4])
with source.open(newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    fieldnames = reader.fieldnames
    rows = list(reader)
if not fieldnames or len(rows) != 12:
    raise ValueError("source probe metadata must contain exactly 12 rows")

# Custom probes choose longest rows first, then cycle through the real frozen
# probe rows. Repeated media receive a probe-only clip_id suffix so the online
# frame-bucket sampler can retain its unique-ID invariant with repeat=1.
ordered = sorted(
    enumerate(rows), key=lambda item: (-int(item[1]["num_frames"]), item[0])
)
selected = []
occurrences = {}
for position in range(steps * 6):
    source_index, source_row = ordered[position % len(ordered)]
    row = dict(source_row)
    count = occurrences.get(source_index, 0) + 1
    occurrences[source_index] = count
    if count > 1:
        row["clip_id"] = f"{row['clip_id']}__full_probe_repeat_{count}"
    selected.append(row)
if len({row["clip_id"] for row in selected}) != len(selected):
    raise ValueError("bounded probe clip_id synthesis was not unique")
if max(int(row["num_frames"]) for row in selected) != expected_max:
    raise ValueError("bounded probe did not retain the maximum-frame sample")
with destination.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(selected)
print(
    f"bounded_probe_metadata={destination} rows={len(selected)} "
    f"optimizer_steps={steps}"
)
PY
}

validate_source_metadata

if [[ "${FORCE_FINAL_GATHERED_CHECKPOINT}" == "1" ]]; then
  SAVE_STEPS="${PROBE_STEPS}"
  DISABLE_MODEL_SAVE=0
  CHECKPOINT_POLICY="forced_on_final_step_and_validated"
else
  SAVE_STEPS=1000000
  DISABLE_MODEL_SAVE=1
  CHECKPOINT_POLICY="disabled_for_memory_throughput_probe"
fi

planned_training_metadata() {
  if (( PROBE_STEPS == 2 )); then
    printf '%s\n' "${PROBE_METADATA}"
  else
    printf '%s/metadata/metadata_probe_%s_steps_%s.csv\n' \
      "${OUTPUT_ROOT}" "${PROBE_MAX_FRAMES}" "${PROBE_STEPS}"
  fi
}

print_plan() {
  cat <<EOF
FineBio full-weight six-GPU bounded probe
  dry_run=${DRY_RUN}
  memory_profile=${FULL_MEMORY_PROFILE}
  optimizer_param_group_max_numel=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}
  trainable_model=dit
  trainable_precision=bf16
  frozen_t5_vae_fp8=${FP8_FROZEN_MODELS}
  noise_stage=${WAN_NOISE_STAGE}
  curriculum_frame_limit=${FRAME_LIMIT}
  source_probe_metadata=${PROBE_METADATA}
  training_metadata=$(planned_training_metadata)
  optimizer_steps=${PROBE_STEPS}
  global_samples=$((PROBE_STEPS * 6))
  cuda_visible_devices=${CUDA_VISIBLE_DEVICES}
  output_root=${OUTPUT_ROOT}
  model_output=${OUTPUT_PATH}
  log_root=${LOG_ROOT}
  checkpoint_policy=${CHECKPOINT_POLICY}
  weights_only_warm_start=${RESUME_FROM_CHECKPOINT:-none}
  disable_model_save=${DISABLE_MODEL_SAVE}
  complete_training_state=disabled
EOF
}

launch_full_weight() {
  local launch_dry_run="$1"
  local metadata_path="$2"
  (
    unset SAVE_TRAINING_STATE_STEPS RESUME_TRAINING_STATE
    DRY_RUN="${launch_dry_run}" \
    FULL_MEMORY_PROFILE="${FULL_MEMORY_PROFILE}" \
    OPTIMIZER_PARAM_GROUP_MAX_NUMEL="${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}" \
    ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
    FP8_FROZEN_MODELS="${FP8_FROZEN_MODELS}" \
    ALLOW_UNVERIFIED_FP8_WITH_ZERO3="${ALLOW_UNVERIFIED_FP8_WITH_ZERO3}" \
    INITIALIZE_MODEL_ON_CPU=1 \
    WAN_NOISE_STAGE="${WAN_NOISE_STAGE}" \
    DATASET_ROOT="${DATASET_ROOT}" \
    METADATA_PATH="${metadata_path}" \
    OUTPUT_PATH="${OUTPUT_PATH}" \
    RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT}" \
    DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}" \
    MODEL_ID="${MODEL_ID}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    HEIGHT=384 WIDTH=512 MAX_PIXELS=196608 NUM_FRAMES=337 \
    BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=1 \
    NUM_EPOCHS=1 DATASET_REPEAT=1 DATASET_NUM_WORKERS=0 \
    TRAIN_SEED="${TRAIN_SEED}" DATA_SEED="${DATA_SEED}" \
    LEARNING_RATE="${LEARNING_RATE}" WEIGHT_DECAY="${WEIGHT_DECAY}" \
    FRAME_BUCKETED_SAMPLING=1 DISABLE_INLINE_VALIDATION=1 \
    DISABLE_MODEL_SAVE="${DISABLE_MODEL_SAVE}" \
    FAIL_ON_NONFINITE_LOSS=1 \
    TRUE_CONSTANT_LR=1 \
    MAX_TRAIN_STEPS="${PROBE_STEPS}" \
    VALIDATION_STEPS=0 SAVE_STEPS="${SAVE_STEPS}" \
    SAVE_TRAINING_STATE=0 \
    ENABLE_CSV_LOG=1 ENABLE_TENSORBOARD_LOG=0 \
    ENABLE_SWANLAB_LOG=0 ENABLE_WANDB_LOG=0 \
    bash "${FULL_LAUNCHER}"
  )
}

print_plan
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_METADATA="${PROBE_METADATA}"
  if (( PROBE_STEPS != 2 )); then
    DRY_METADATA="$(mktemp /tmp/finebio_full_probe_metadata.XXXXXX.csv)"
    make_bounded_metadata "${DRY_METADATA}"
  fi
  if launch_full_weight 1 "${DRY_METADATA}"; then
    dry_status=0
  else
    dry_status=$?
  fi
  if [[ "${DRY_METADATA}" != "${PROBE_METADATA}" ]]; then
    rm -f -- "${DRY_METADATA}"
  fi
  printf 'probe_dry_run=complete; no GPU query or persistent artifact was created.\n'
  exit "${dry_status}"
fi

for required_command in nvidia-smi flock rg sha256sum awk df; do
  command -v "${required_command}" >/dev/null 2>&1 \
    || die "Missing required command: ${required_command}"
done

disk_probe="${OUTPUT_ROOT}"
while [[ ! -e "${disk_probe}" && "${disk_probe}" != "/" ]]; do
  disk_probe="$(dirname "${disk_probe}")"
done
available_kib="$(df -Pk "${disk_probe}" | awk 'NR == 2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || die "Cannot determine output disk space."
(( available_kib >= MIN_FREE_DISK_GIB * 1024 * 1024 )) \
  || die "Output filesystem has less than ${MIN_FREE_DISK_GIB} GiB free."

mkdir -p "$(dirname "${OUTPUT_ROOT}")"
exec 9>>"$(dirname "${OUTPUT_ROOT}")/.finebio_full_6gpu_probe.lock"
flock -n 9 || die "Another full-weight six-GPU probe holds the output lock."
[[ ! -e "${OUTPUT_ROOT}" ]] \
  || die "OUTPUT_ROOT appeared during preflight: ${OUTPUT_ROOT}"
mkdir -p "${LOG_ROOT}" "${OUTPUT_ROOT}/metadata"

if (( PROBE_STEPS == 2 )); then
  TRAIN_METADATA="${PROBE_METADATA}"
else
  TRAIN_METADATA="$(planned_training_metadata)"
  make_bounded_metadata "${TRAIN_METADATA}"
fi

TRAIN_LOG="${LOG_ROOT}/train.log"
GPU_TELEMETRY="${LOG_ROOT}/gpu_telemetry.tsv"
STEP_EVENTS="${LOG_ROOT}/step_events.tsv"
PEAK_RESET_LOG="${LOG_ROOT}/nvidia_smi_peak_reset.log"
LEDGER_VALIDATION_LOG="${LOG_ROOT}/ledger_validation.log"
CHECKPOINT_VALIDATION_LOG="${LOG_ROOT}/checkpoint_validation.log"
METRICS_PATH="${OUTPUT_PATH}/csv_log/metrics.csv"
LEDGER_PATH="${OUTPUT_PATH}/epoch_sample_ledger_epoch_0000.json"
EXPECTED_CHECKPOINT="${OUTPUT_PATH}/step-${PROBE_STEPS}.safetensors"

{
  printf 'probe_mode=full_weight\n'
  printf 'memory_profile=%s\n' "${FULL_MEMORY_PROFILE}"
  printf 'optimizer_param_group_max_numel=%s\n' "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}"
  printf 'noise_stage=%s\n' "${WAN_NOISE_STAGE}"
  printf 'frame_limit=%s\n' "${FRAME_LIMIT}"
  printf 'probe_max_frames=%s\n' "${PROBE_MAX_FRAMES}"
  printf 'optimizer_steps=%s\n' "${PROBE_STEPS}"
  printf 'global_samples=%s\n' "$((PROBE_STEPS * 6))"
  printf 'learning_rate=%s\n' "${LEARNING_RATE}"
  printf 'scheduler=true_constant_no_warmup\n'
  printf 'finite_loss_gradient_gate=required\n'
  printf 'source_probe_metadata=%s\n' "${PROBE_METADATA}"
  printf 'training_metadata=%s\n' "${TRAIN_METADATA}"
  printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"
  printf 'output_path=%s\n' "${OUTPUT_PATH}"
  printf 'log_root=%s\n' "${LOG_ROOT}"
  printf 'checkpoint_policy=%s\n' "${CHECKPOINT_POLICY}"
  printf 'weights_only_warm_start=%s\n' "${RESUME_FROM_CHECKPOINT:-none}"
  printf 'disable_model_save=%s\n' "${DISABLE_MODEL_SAVE}"
  printf 'save_complete_training_state=0\n'
  printf 'resume_complete_training_state=none\n'
  printf 'frozen_t5_vae_fp8=%s\n' "${FP8_FROZEN_MODELS}"
  printf 'trainable_dit_precision=bf16\n'
} >"${OUTPUT_ROOT}/probe_config.txt"

{
  printf 'started_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'git_head=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
  sha256sum -- \
    "${BASH_SOURCE[0]}" "${FULL_LAUNCHER}" "${ACCELERATE_CONFIG}" \
    "${PROBE_METADATA}" "${TRAIN_METADATA}" "${BASE_INDEX}"
  if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
    sha256sum -- "${RESUME_FROM_CHECKPOINT}"
  fi
} >"${OUTPUT_ROOT}/provenance.txt"

gpu_snapshot() {
  nvidia-smi \
    --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits
}

check_gpu_idle() {
  local context="$1"
  local respect_busy_override="${2:-1}"
  local snapshot gpu used total util
  local selected=0
  local bad=0
  snapshot="$(gpu_snapshot)" || return 1
  while IFS=',' read -r gpu used total util; do
    gpu="${gpu//[[:space:]]/}"
    used="${used//[[:space:]]/}"
    total="${total//[[:space:]]/}"
    util="${util//[[:space:]]/}"
    if [[ -z "${gpu}" || -z "${SELECTED_GPU_IDS[${gpu}]:-}" ]]; then
      continue
    fi
    selected=$((selected + 1))
    if [[ ! "${used}" =~ ^[0-9]+$ || ! "${total}" =~ ^[0-9]+$ \
       || ! "${util}" =~ ^[0-9]+$ ]]; then
      printf '%s: non-numeric telemetry for GPU %s.\n' \
        "${context}" "${gpu}" >&2
      bad=1
      continue
    fi
    if (( total < HEADROOM_GATE_MIB )); then
      printf '%s: GPU %s has only %s MiB total memory.\n' \
        "${context}" "${gpu}" "${total}" >&2
      bad=1
    fi
    if [[ "${respect_busy_override}" != "1" || "${ALLOW_BUSY_GPUS}" != "1" ]]; then
      if (( used > MAX_INITIAL_GPU_MEMORY_MIB \
         || util > MAX_INITIAL_GPU_UTILIZATION_PCT )); then
        printf '%s: GPU %s is busy (used=%s MiB, util=%s%%).\n' \
          "${context}" "${gpu}" "${used}" "${util}" >&2
        bad=1
      fi
    fi
  done <<<"${snapshot}"
  if (( selected != 6 )); then
    printf '%s: nvidia-smi exposed %s of six selected GPUs.\n' \
      "${context}" "${selected}" >&2
    bad=1
  fi
  return "${bad}"
}

NVIDIA_SMI_PEAK_RESET_STATUS="disabled"
reset_nvidia_smi_peaks() {
  : >"${PEAK_RESET_LOG}"
  if [[ "${RESET_NVIDIA_SMI_PEAKS}" != "1" ]]; then
    printf 'reset_status=disabled\n' >>"${PEAK_RESET_LOG}"
    return 0
  fi
  local successes=0
  local gpu_id
  for gpu_id in "${GPU_IDS[@]}"; do
    # NVIDIA accounting tracks per-process maximum memory. Clearing accounted
    # applications is the closest nvidia-smi peak reset; it can require admin
    # permissions or accounting mode, so failure is recorded but is not fatal.
    if nvidia-smi --id="${gpu_id}" --clear-accounted-apps \
      >/dev/null 2>&1; then
      printf 'gpu=%s reset=ok\n' "${gpu_id}" >>"${PEAK_RESET_LOG}"
      successes=$((successes + 1))
    else
      printf 'gpu=%s reset=unavailable\n' "${gpu_id}" >>"${PEAK_RESET_LOG}"
    fi
  done
  if (( successes == 6 )); then
    NVIDIA_SMI_PEAK_RESET_STATUS="all"
  elif (( successes > 0 )); then
    NVIDIA_SMI_PEAK_RESET_STATUS="partial"
  else
    NVIDIA_SMI_PEAK_RESET_STATUS="unavailable"
  fi
  printf 'reset_status=%s\n' "${NVIDIA_SMI_PEAK_RESET_STATUS}" \
    >>"${PEAK_RESET_LOG}"
}

monitor_training() {
  local train_pid="$1"
  local last_step=0
  local now_ns now_utc mem_available snapshot current_step
  local gpu used total util
  printf 'unix_ns\tutc\tgpu\tused_mib\ttotal_mib\tutilization_pct\tmem_available_kib\n' \
    >"${GPU_TELEMETRY}"
  printf 'unix_ns\tstep\n' >"${STEP_EVENTS}"
  while kill -0 "${train_pid}" 2>/dev/null; do
    now_ns="$(date +%s%N)"
    now_utc="$(date -u +%FT%TZ)"
    mem_available="$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo)"
    snapshot="$(gpu_snapshot 2>/dev/null || true)"
    while IFS=',' read -r gpu used total util; do
      gpu="${gpu//[[:space:]]/}"
      used="${used//[[:space:]]/}"
      total="${total//[[:space:]]/}"
      util="${util//[[:space:]]/}"
      if [[ -n "${gpu}" && -n "${SELECTED_GPU_IDS[${gpu}]:-}" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
          "${now_ns}" "${now_utc}" "${gpu}" "${used}" "${total}" \
          "${util}" "${mem_available:-unknown}" >>"${GPU_TELEMETRY}"
      fi
    done <<<"${snapshot}"
    if [[ -s "${METRICS_PATH}" ]]; then
      current_step="$(
        awk -F, '$2 == "train/loss" && $1 ~ /^[0-9]+$/ && $1 + 0 > max {max=$1+0}
          END {print max+0}' "${METRICS_PATH}"
      )"
      while (( last_step < current_step )); do
        last_step=$((last_step + 1))
        printf '%s\t%s\n' "${now_ns}" "${last_step}" >>"${STEP_EVENTS}"
      done
    fi
    sleep "${MONITOR_INTERVAL_SECONDS}"
  done
  now_ns="$(date +%s%N)"
  now_utc="$(date -u +%FT%TZ)"
  mem_available="$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo)"
  snapshot="$(gpu_snapshot 2>/dev/null || true)"
  while IFS=',' read -r gpu used total util; do
    gpu="${gpu//[[:space:]]/}"
    used="${used//[[:space:]]/}"
    total="${total//[[:space:]]/}"
    util="${util//[[:space:]]/}"
    if [[ -n "${gpu}" && -n "${SELECTED_GPU_IDS[${gpu}]:-}" ]]; then
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now_ns}" "${now_utc}" "${gpu}" "${used}" "${total}" \
        "${util}" "${mem_available:-unknown}" >>"${GPU_TELEMETRY}"
    fi
  done <<<"${snapshot}"
}

wait_for_gpu_release() {
  local waited=0
  while ! check_gpu_idle "post-probe GPU release" 0 >/dev/null 2>&1; do
    if (( waited >= GPU_RELEASE_TIMEOUT_SECONDS )); then
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

validate_probe_ledger() {
  "${PYTHON}" - \
    "${LEDGER_PATH}" "${TRAIN_METADATA}" "${PROBE_STEPS}" \
    "${PROBE_MAX_FRAMES}" <<'PY'
import csv
import hashlib
import json
import pathlib
import sys

ledger_path = pathlib.Path(sys.argv[1])
metadata_path = pathlib.Path(sys.argv[2])
steps = int(sys.argv[3])
max_frames = int(sys.argv[4])
expected_samples = steps * 6
with ledger_path.open(encoding="utf-8") as handle:
    ledger = json.load(handle)
with metadata_path.open(newline="", encoding="utf-8") as handle:
    metadata_rows = list(csv.DictReader(handle))
metadata_sha256 = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
errors = []
expected = {
    "sampler_policy": "online_frame_bucket_global_groups",
    "world_size": 6,
    "num_metadata_samples": expected_samples,
    "num_global_samples": expected_samples,
}
for key, value in expected.items():
    if ledger.get(key) != value:
        errors.append(f"{key}: expected {value!r}, found {ledger.get(key)!r}")
if len(metadata_rows) != expected_samples:
    errors.append(f"metadata rows: expected {expected_samples}, got {len(metadata_rows)}")
if ledger.get("per_rank_counts") != {str(rank): steps for rank in range(6)}:
    errors.append("per_rank_counts do not equal the requested optimizer steps")
if ledger.get("padding_duplicates") != []:
    errors.append("bounded probe unexpectedly required padding duplicates")
fingerprint = ledger.get("metadata_fingerprint", {})
if fingerprint.get("sha256") != metadata_sha256:
    errors.append("ledger metadata SHA-256 drift")
samples = ledger.get("samples")
if not isinstance(samples, list) or len(samples) != expected_samples:
    errors.append("ledger sample count drift")
else:
    frames = [sample.get("num_frames") for sample in samples]
    if any(
        not isinstance(value, int) or value <= 0 or value > max_frames
        or (value - 1) % 4 for value in frames
    ):
        errors.append("ledger contains invalid frame counts")
    elif max(frames) != max_frames:
        errors.append("ledger did not retain the maximum-frame probe sample")
if errors:
    raise ValueError("; ".join(errors))
print(
    f"validated_probe_ledger={ledger_path} optimizer_steps={steps} "
    f"global_samples={expected_samples}"
)
PY
}

summarize_gpu_memory() {
  awk -F'\t' -v selected="${CUDA_VISIBLE_DEVICES}" '
    BEGIN {
      count=split(selected, ids, ",")
      for (i=1; i<=count; i++) wanted[ids[i]]=1
    }
    NR > 1 && ($3 in wanted) && $4 ~ /^[0-9]+$/ && $5 ~ /^[0-9]+$/ {
      gpu=$3; used=$4+0; total[gpu]=$5+0; samples[gpu]++
      if (!(gpu in peak) || used > peak[gpu]) peak[gpu]=used
    }
    END {
      valid=1; worst=-1; peaks=""
      for (i=1; i<=count; i++) {
        gpu=ids[i]
        if (!(gpu in samples)) {valid=0; value="missing"}
        else {
          value=peak[gpu]; headroom=total[gpu]-peak[gpu]
          if (worst < 0 || headroom < worst) worst=headroom
        }
        peaks=peaks (i == 1 ? "" : ",") gpu ":" value
      }
      printf "%s\t%s\t%s\n", valid, peaks, worst
    }' "${GPU_TELEMETRY}"
}

ACTIVE_TRAIN_PID=""
ACTIVE_MONITOR_PID=""
stop_active_children() {
  if [[ -n "${ACTIVE_MONITOR_PID}" ]] \
    && kill -0 "${ACTIVE_MONITOR_PID}" 2>/dev/null; then
    kill "${ACTIVE_MONITOR_PID}" 2>/dev/null || true
  fi
  if [[ -n "${ACTIVE_TRAIN_PID}" ]] \
    && kill -0 "${ACTIVE_TRAIN_PID}" 2>/dev/null; then
    kill -TERM "${ACTIVE_TRAIN_PID}" 2>/dev/null || true
  fi
}
trap stop_active_children EXIT
trap 'stop_active_children; exit 130' INT
trap 'stop_active_children; exit 143' TERM

check_gpu_idle "before full-weight probe" \
  || die "GPU idle guard failed; use ALLOW_BUSY_GPUS=1 only intentionally."
reset_nvidia_smi_peaks

printf '[%s] starting full-weight probe\n' "$(date -u +%FT%TZ)" \
  | tee -a "${TRAIN_LOG}"
start_seconds="$(date +%s)"
launch_full_weight 0 "${TRAIN_METADATA}" >>"${TRAIN_LOG}" 2>&1 &
ACTIVE_TRAIN_PID=$!
monitor_training "${ACTIVE_TRAIN_PID}" &
ACTIVE_MONITOR_PID=$!

if wait "${ACTIVE_TRAIN_PID}"; then
  trainer_status=0
else
  trainer_status=$?
fi
ACTIVE_TRAIN_PID=""
if wait "${ACTIVE_MONITOR_PID}"; then
  monitor_status=0
else
  monitor_status=$?
fi
ACTIVE_MONITOR_PID=""
elapsed_seconds=$(( $(date +%s) - start_seconds ))

if wait_for_gpu_release; then
  release_status=0
else
  release_status=1
fi

optimizer_steps=0
mean_step_time_seconds="na"
last_step_time_seconds="na"
mean_samples_per_second="na"
last_samples_per_second="na"
step_time_metric_count=0
samples_per_second_metric_count=0
loss_metric_count=0
nonfinite_loss_count=0
gradient_norm_metric_count=0
invalid_gradient_norm_count=0
skipped_step_metric_count=0
skipped_step_count=0
learning_rate_metric_count=0
learning_rate_mismatch_count=0
if [[ -s "${METRICS_PATH}" ]]; then
  optimizer_steps="$(
    awk -F, '$2 == "train/loss" && $1 ~ /^[0-9]+$/ {seen[$1]=1}
      END {for (step in seen) count++; print count+0}' "${METRICS_PATH}"
  )"
  throughput_stats="$(
    awk -F, '
      {
        value = $3
        sub(/\r$/, "", value)
        if ($2 == "train/step_time_seconds" && value ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && value + 0 > 0) {
          step_sum += value; step_count++; last_step = value
        }
        if ($2 == "train/samples_per_second" && value ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && value + 0 > 0) {
          rate_sum += value; rate_count++; last_rate = value
        }
      }
      END {
        mean_step = step_count ? sprintf("%.6f", step_sum / step_count) : "na"
        final_step = step_count ? sprintf("%.6f", last_step) : "na"
        mean_rate = rate_count ? sprintf("%.6f", rate_sum / rate_count) : "na"
        final_rate = rate_count ? sprintf("%.6f", last_rate) : "na"
        printf "%s\t%s\t%s\t%s\t%d\t%d\n", \
          mean_step, final_step, mean_rate, final_rate, step_count, rate_count
      }' "${METRICS_PATH}"
  )"
  IFS=$'\t' read -r \
    mean_step_time_seconds last_step_time_seconds \
    mean_samples_per_second last_samples_per_second \
    step_time_metric_count samples_per_second_metric_count <<<"${throughput_stats}"
  numeric_stats="$(
    awk -F, -v expected_lr="${LEARNING_RATE}" '
      function is_nonfinite(value, lowered) {
        lowered = tolower(value)
        return lowered ~ /^([+-]?(nan|inf(inity)?))$/
      }
      function is_number(value) {
        return value ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/
      }
      NR > 1 {
        value = $3
        sub(/\r$/, "", value)
        if ($2 == "train/loss") { loss_count++; bad_loss += is_nonfinite(value) || !is_number(value) }
        else if ($2 == "train/gradient_norm") {
          gradient_count++
          invalid_gradient += is_nonfinite(value) || !is_number(value) || value + 0 <= 0
        } else if ($2 == "train/optimizer_step_skipped") {
          skipped_count++
          skipped_steps += !is_number(value) || value + 0 != 0
        } else if ($2 == "train/learning_rate") {
          learning_rate_count++
          if (is_nonfinite(value) || !is_number(value)) bad_learning_rate++
          else {
            difference = value - expected_lr
            if (difference < 0) difference = -difference
            tolerance = (expected_lr < 0 ? -expected_lr : expected_lr) * 1e-9 + 1e-15
            bad_learning_rate += difference > tolerance
          }
        }
      }
      END {
        printf "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", \
          loss_count+0, bad_loss+0, \
          gradient_count+0, invalid_gradient+0, \
          skipped_count+0, skipped_steps+0, \
          learning_rate_count+0, bad_learning_rate+0
      }' "${METRICS_PATH}"
  )"
  IFS=$'\t' read -r \
    loss_metric_count nonfinite_loss_count \
    gradient_norm_metric_count invalid_gradient_norm_count \
    skipped_step_metric_count skipped_step_count \
    learning_rate_metric_count learning_rate_mismatch_count <<<"${numeric_stats}"
fi

ledger_ok=0
if [[ -s "${LEDGER_PATH}" ]] \
  && validate_probe_ledger >"${LEDGER_VALIDATION_LOG}" 2>&1; then
  ledger_ok=1
fi

forbidden_state=""
if [[ -d "${OUTPUT_PATH}" ]]; then
  forbidden_state="$(
    find "${OUTPUT_PATH}" -maxdepth 1 -type d \
      -name 'training_state-step-*' -print -quit
  )"
fi

checkpoint_status="disabled_no_checkpoint"
checkpoint_path="none"
observed_checkpoint=""
if [[ -d "${OUTPUT_PATH}" ]]; then
  observed_checkpoint="$(
    find "${OUTPUT_PATH}" -maxdepth 1 -type f \
      \( -name 'step-*.safetensors' -o -name 'epoch-*.safetensors' \) \
      -print -quit
  )"
fi
if [[ -n "${observed_checkpoint}" ]]; then
  checkpoint_path="${observed_checkpoint}"
fi
if [[ "${FORCE_FINAL_GATHERED_CHECKPOINT}" == "1" ]]; then
  checkpoint_status="invalid_or_missing"
  if [[ -s "${EXPECTED_CHECKPOINT}" ]] \
    && "${PYTHON}" "${FULL_CHECKPOINT_VALIDATOR}" \
      --checkpoint "${EXPECTED_CHECKPOINT}" --base-index "${BASE_INDEX}" \
      >"${CHECKPOINT_VALIDATION_LOG}" 2>&1; then
    checkpoint_status="valid"
    checkpoint_path="${EXPECTED_CHECKPOINT}"
  fi
elif [[ -n "${observed_checkpoint}" ]]; then
  checkpoint_status="disabled_but_observed"
fi

memory_stats="$(summarize_gpu_memory)"
IFS=$'\t' read -r memory_valid peak_used_mib worst_headroom_mib \
  <<<"${memory_stats}"

oom=0
if rg -qi \
  'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory' \
  "${TRAIN_LOG}"; then
  oom=1
fi

failures=()
if (( trainer_status != 0 )); then
  if (( oom == 1 )); then
    failures+=(oom)
  else
    failures+=("trainer_exit_${trainer_status}")
  fi
fi
(( monitor_status == 0 )) || failures+=("monitor_exit_${monitor_status}")
(( optimizer_steps == PROBE_STEPS )) \
  || failures+=("optimizer_steps_${optimizer_steps}_expected_${PROBE_STEPS}")
(( loss_metric_count == PROBE_STEPS )) || failures+=("loss_metrics_${loss_metric_count}_expected_${PROBE_STEPS}")
(( nonfinite_loss_count == 0 )) || failures+=("nonfinite_losses_${nonfinite_loss_count}")
(( gradient_norm_metric_count == PROBE_STEPS )) || failures+=("gradient_norm_metrics_${gradient_norm_metric_count}_expected_${PROBE_STEPS}")
(( invalid_gradient_norm_count == 0 )) || failures+=("invalid_gradient_norms_${invalid_gradient_norm_count}")
(( skipped_step_metric_count == PROBE_STEPS )) || failures+=("skipped_step_metrics_${skipped_step_metric_count}_expected_${PROBE_STEPS}")
(( skipped_step_count == 0 )) || failures+=("skipped_optimizer_steps_${skipped_step_count}")
(( learning_rate_metric_count == PROBE_STEPS )) || failures+=("learning_rate_metrics_${learning_rate_metric_count}_expected_${PROBE_STEPS}")
(( learning_rate_mismatch_count == 0 )) || failures+=("learning_rate_mismatches_${learning_rate_mismatch_count}")
(( step_time_metric_count == PROBE_STEPS )) \
  || failures+=("step_time_metrics_${step_time_metric_count}_expected_${PROBE_STEPS}")
(( samples_per_second_metric_count == PROBE_STEPS )) \
  || failures+=("throughput_metrics_${samples_per_second_metric_count}_expected_${PROBE_STEPS}")
if ! grep -Fq "Verified trainable parameters finite at step ${PROBE_STEPS};" "${TRAIN_LOG}"; then
  failures+=(missing_final_parameter_finiteness_confirmation)
fi
if [[ "${FULL_MEMORY_PROFILE}" == zero2* ]] && ! grep -Eq \
  "Optimizer parameters split into [1-9][0-9]* groups; max_numel=[1-9][0-9]*  configured_limit=${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}[.]" \
  "${TRAIN_LOG}"; then
  failures+=(missing_optimizer_parameter_group_confirmation)
fi

if [[ "${mean_step_time_seconds}" == "na" \
   || "${mean_samples_per_second}" == "na" ]]; then
  failures+=(missing_throughput_metrics)
fi
(( ledger_ok == 1 )) || failures+=(invalid_or_missing_ledger)
[[ -z "${forbidden_state}" ]] || failures+=(forbidden_complete_training_state)
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]] \
  && ! grep -Fq "Loaded checkpoint from ${RESUME_FROM_CHECKPOINT}. 1095 keys are available." "${TRAIN_LOG}"; then
  failures+=(strict_warm_start_confirmation_missing)
fi
if [[ "${FORCE_FINAL_GATHERED_CHECKPOINT}" == "1" \
   && "${checkpoint_status}" != "valid" ]]; then
  failures+=(invalid_or_missing_full_checkpoint)
fi
if [[ "${FORCE_FINAL_GATHERED_CHECKPOINT}" == "0" \
   && "${checkpoint_status}" != "disabled_no_checkpoint" ]]; then
  failures+=(unexpected_model_checkpoint)
fi
[[ "${memory_valid}" == "1" ]] || failures+=(missing_gpu_telemetry)
if [[ "${memory_valid}" == "1" ]] \
  && (( worst_headroom_mib < HEADROOM_GATE_MIB )); then
  failures+=("headroom_${worst_headroom_mib}_below_${HEADROOM_GATE_MIB}")
fi
(( release_status == 0 )) || failures+=(gpu_release_timeout)

if (( ${#failures[@]} == 0 )); then
  gate="pass"
  reason="accepted"
else
  gate="fail"
  reason="$(IFS=,; printf '%s' "${failures[*]}")"
fi

RESULTS_TSV="${OUTPUT_ROOT}/probe_result.tsv"
printf '%s\n' \
  $'gate\treason\tprofile\tnoise_stage\tframe_limit\tprobe_max_frames\trequested_steps\toptimizer_steps\ttrainer_status\tmonitor_status\trelease_status\telapsed_seconds\tmean_step_time_seconds\tlast_step_time_seconds\tmean_samples_per_second\tlast_samples_per_second\tpeak_reset\tpeak_used_mib_by_gpu\tworst_headroom_mib\tledger_ok\tdisable_model_save\tcheckpoint_status\tcheckpoint_path\toutput_path\tlog_path\ttelemetry_path\toptimizer_param_group_max_numel' \
  >"${RESULTS_TSV}"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "${gate}" "${reason}" "${FULL_MEMORY_PROFILE}" "${WAN_NOISE_STAGE}" \
  "${FRAME_LIMIT}" "${PROBE_MAX_FRAMES}" "${PROBE_STEPS}" \
  "${optimizer_steps}" "${trainer_status}" "${monitor_status}" \
  "${release_status}" "${elapsed_seconds}" \
  "${mean_step_time_seconds}" "${last_step_time_seconds}" \
  "${mean_samples_per_second}" "${last_samples_per_second}" \
  "${NVIDIA_SMI_PEAK_RESET_STATUS}" "${peak_used_mib}" \
  "${worst_headroom_mib}" "${ledger_ok}" "${DISABLE_MODEL_SAVE}" \
  "${checkpoint_status}" \
  "${checkpoint_path}" "${OUTPUT_PATH}" "${TRAIN_LOG}" "${GPU_TELEMETRY}" \
  "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL:-none}" \
  >>"${RESULTS_TSV}"
printf '%s\n' "${gate}" >"${OUTPUT_ROOT}/STATUS"

printf '[%s] full-weight probe %s: %s\n' \
  "$(date -u +%FT%TZ)" "${gate}" "${reason}"
printf 'results=%s\ntelemetry=%s\ntrain_log=%s\n' \
  "${RESULTS_TSV}" "${GPU_TELEMETRY}" "${TRAIN_LOG}"

if [[ "${gate}" != "pass" ]]; then
  exit 1
fi
