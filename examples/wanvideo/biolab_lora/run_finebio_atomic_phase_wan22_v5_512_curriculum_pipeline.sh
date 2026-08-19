#!/usr/bin/env bash
set -Eeuo pipefail

# End-to-end, fail-closed orchestration for the frozen FineBio Step-2 v5
# 512x384 extraction and the cumulative clip-length curriculum.
#
# This script does not start or resume extraction.  It may be launched while
# the approved parallel extractor is already running; it pins that extractor
# parent, waits for the canonical FULL_EXTRACTION.json commit, and refuses to
# advance if the parent dies first.  Training starts only after extraction,
# handoff, curriculum, and six-GPU memory-probe gates have all passed.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

DRY_RUN="${DRY_RUN:-0}"
POLL_SECONDS="${POLL_SECONDS:-30}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml}"

PLAN_ROOT="${PLAN_ROOT:-${REPO_ROOT}/data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5}"
EXTRACTION_PROFILE="${EXTRACTION_PROFILE:-${PLAN_ROOT}/approved_extraction_profile_exactpts_512x384_337f_v1.json}"
DATASET_ROOT="${DATASET_ROOT:-/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1}"
CURRICULUM_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"

JOB_ROOT="${JOB_ROOT:-/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731}"
PROBE_ROOT="${PROBE_ROOT:-${JOB_ROOT}/memory_probe_v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/outputs/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731}"

PARALLEL_EXTRACTOR="${REPO_ROOT}/examples/wanvideo/biolab_lora/parallel_materialize_finebio_atomic_phase_wan22_step2_exact_pts.py"
CORE_EXTRACTOR="${REPO_ROOT}/examples/wanvideo/biolab_lora/extract_finebio_atomic_phase_wan22_step2_exact_pts.py"
FINALIZER="${REPO_ROOT}/examples/wanvideo/biolab_lora/finalize_finebio_atomic_phase_wan22_step2_v5_dataset.py"
CURRICULUM_BUILDER="${REPO_ROOT}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_length_curriculum.py"
PROBE_SCRIPT="${REPO_ROOT}/examples/wanvideo/biolab_lora/probe_finebio_atomic_phase_wan22_v5_512_curriculum_6gpu.sh"
TRAINING_LAUNCHER="${REPO_ROOT}/examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_lora.sh"
TRAIN_SCRIPT="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"

FULL_EXTRACTION="${DATASET_ROOT}/FULL_EXTRACTION.json"
HANDOFF="${DATASET_ROOT}/TRAINING_HANDOFF.json"
CURRICULUM_MANIFEST="${CURRICULUM_ROOT}/CURRICULUM_MANIFEST.json"
SELECTED_CONFIG="${PROBE_ROOT}/selected_config.env"
PROBE_RESULTS="${PROBE_ROOT}/probe_results.tsv"

PIPELINE_LOG="${JOB_ROOT}/pipeline.log"
STATUS_FILE="${JOB_ROOT}/PIPELINE_STATUS"
PID_FILE="${JOB_ROOT}/PIPELINE_PID"
PROVENANCE_FILE="${JOB_ROOT}/PIPELINE_PROVENANCE.txt"
COMPLETION_FILE="${JOB_ROOT}/PIPELINE_COMPLETED"
FAILURE_FILE="${JOB_ROOT}/PIPELINE_FAILED"
LOCK_FILE="${JOB_ROOT}/.pipeline.lock"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  return 2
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

require_nonempty_file() {
  local path="$1"
  [[ -f "${path}" && -s "${path}" ]] \
    || die "Missing or empty regular file: ${path}"
}

sha256_file() {
  sha256sum -- "$1" | awk '{print $1}'
}

assert_sha256_file() {
  local path="$1"
  local expected="$2"
  local description="$3"
  local actual
  require_nonempty_file "${path}"
  actual="$(sha256_file "${path}")"
  [[ "${actual}" == "${expected}" ]] \
    || die "${description} changed after pipeline provenance was frozen: ${path}"
}

write_atomic_lines() {
  local destination="$1"
  shift
  local temporary="${destination}.tmp.$$"
  printf '%s\n' "$@" >"${temporary}"
  mv -- "${temporary}" "${destination}"
}

write_status() {
  local state="$1"
  local detail="${2:-}"
  detail="${detail//$'\n'/ }"
  write_atomic_lines \
    "${STATUS_FILE}" \
    "pipeline_state=${state}" \
    "updated_at_utc=$(date -u +%FT%TZ)" \
    "pipeline_pid=$$" \
    "detail=${detail}"
}

declare -a PROVENANCE_LINES=()

add_provenance() {
  PROVENANCE_LINES+=("$1")
  write_atomic_lines "${PROVENANCE_FILE}" "${PROVENANCE_LINES[@]}"
}

handle_error() {
  local status="$1"
  local line="$2"
  local command="$3"
  trap - ERR INT TERM HUP
  set +e
  write_status \
    "FAILED" \
    "exit=${status}; line=${line}; command=${command//$'\n'/ }"
  write_atomic_lines \
    "${FAILURE_FILE}" \
    "failed_at_utc=$(date -u +%FT%TZ)" \
    "pipeline_pid=$$" \
    "exit_status=${status}" \
    "line=${line}" \
    "command=${command//$'\n'/ }"
  printf '[%s] pipeline FAILED at line %s (exit %s): %s\n' \
    "$(date -u +%FT%TZ)" "${line}" "${status}" "${command}" >&2
  exit "${status}"
}

handle_signal() {
  local signal="$1"
  local status=130
  [[ "${signal}" == "TERM" ]] && status=143
  [[ "${signal}" == "HUP" ]] && status=129
  trap - ERR INT TERM HUP
  set +e
  write_status "INTERRUPTED" "signal=${signal}"
  write_atomic_lines \
    "${FAILURE_FILE}" \
    "failed_at_utc=$(date -u +%FT%TZ)" \
    "pipeline_pid=$$" \
    "exit_status=${status}" \
    "signal=${signal}"
  printf '[%s] pipeline interrupted by %s\n' \
    "$(date -u +%FT%TZ)" "${signal}" >&2
  exit "${status}"
}

receipt_count() {
  local receipt_root="${DATASET_ROOT}/.receipts"
  if [[ ! -d "${receipt_root}" ]]; then
    printf '0\n'
    return
  fi
  find "${receipt_root}" -type f -name '*.json' -printf '.' | wc -c
}

find_extractor_parent() {
  local basename
  local profile_basename
  local plan_basename
  local pid
  local args
  local state
  local sid
  local elapsed
  local priority
  local best_pid=""
  local best_priority=-1
  local best_elapsed=-1
  local has_matching_child
  local child
  local child_args
  local -a candidates=()

  basename="$(basename "${PARALLEL_EXTRACTOR}")"
  profile_basename="$(basename "${EXTRACTION_PROFILE}")"
  plan_basename="$(basename "${PLAN_ROOT}")"
  mapfile -t candidates < <(pgrep -f "${basename}" || true)

  for pid in "${candidates[@]}"; do
    [[ "${pid}" =~ ^[1-9][0-9]*$ ]] || continue
    args="$(ps -ww -o args= -p "${pid}" 2>/dev/null || true)"
    [[ "${args}" == *"${basename}"* ]] || continue
    [[ "${args}" == *"${profile_basename}"* ]] || continue
    [[ "${args}" == *"${plan_basename}"* ]] || continue
    [[ " ${args} " == *" --run "* ]] || continue
    state="$(ps -o stat= -p "${pid}" 2>/dev/null | tr -d '[:space:]' || true)"
    [[ -n "${state}" && "${state}" != Z* ]] || continue
    sid="$(ps -o sid= -p "${pid}" 2>/dev/null | tr -d '[:space:]' || true)"
    elapsed="$(ps -o etimes= -p "${pid}" 2>/dev/null | tr -d '[:space:]' || true)"
    [[ "${sid}" =~ ^[1-9][0-9]*$ && "${elapsed}" =~ ^[0-9]+$ ]] || continue

    priority=0
    if [[ "${pid}" == "${sid}" ]]; then
      priority=2
    else
      has_matching_child=0
      while IFS= read -r child; do
        [[ "${child}" =~ ^[1-9][0-9]*$ ]] || continue
        child_args="$(ps -ww -o args= -p "${child}" 2>/dev/null || true)"
        if [[ "${child_args}" == *"${basename}"* ]]; then
          has_matching_child=1
          break
        fi
      done < <(pgrep -P "${pid}" || true)
      (( has_matching_child == 1 )) && priority=1
    fi

    # A worker orphan has neither session leadership nor matching children.
    (( priority > 0 )) || continue
    if (( priority > best_priority )) \
      || { (( priority == best_priority )) && (( elapsed > best_elapsed )); }; then
      best_pid="${pid}"
      best_priority="${priority}"
      best_elapsed="${elapsed}"
    fi
  done

  [[ -n "${best_pid}" ]] && printf '%s\n' "${best_pid}"
}

validate_selected_config() {
  local path="$1"
  local line
  local name
  local value
  local count=0
  declare -A seen=()

  require_nonempty_file "${path}"
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ "${line}" == *=* ]] || die "Malformed selected-config line: ${line}"
    name="${line%%=*}"
    value="${line#*=}"
    [[ -z "${seen[${name}]:-}" ]] \
      || die "Duplicate selected-config variable: ${name}"
    seen["${name}"]=1
    case "${name}" in
      CURRICULUM_MEMORY_PROBE_STATUS)
        [[ "${value}" == "pass" ]] \
          || die "Probe did not emit pass status."
        ;;
      CURRICULUM_MEMORY_HEADROOM_GATE_MIB)
        [[ "${value}" =~ ^[1-9][0-9]*$ ]] \
          || die "Invalid probe headroom gate: ${value}"
        ;;
      CURRICULUM_MEMORY_PROBE_RESULTS)
        [[ "${value}" == "${PROBE_RESULTS}" ]] \
          || die "Probe results path differs from the pinned path."
        ;;
      RUN_NOISE_STAGES)
        [[ "${value}" == 'high\ low' ]] \
          || die "Probe selected unexpected noise stages: ${value}"
        ;;
      RUN_CURRICULUM_STAGES)
        [[ "${value}" == '121\ 161\ 337' ]] \
          || die "Probe selected unexpected curriculum stages: ${value}"
        ;;
      STAGE[123]_USE_GRADIENT_CHECKPOINTING|\
      STAGE[123]_USE_GRADIENT_CHECKPOINTING_OFFLOAD)
        [[ "${value}" == "0" || "${value}" == "1" ]] \
          || die "Invalid selected boolean ${name}=${value}"
        ;;
      STAGE[123]_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES)
        [[ "${value}" == "''" || "${value}" =~ ^[1-9][0-9]*$ ]] \
          || die "Invalid selected frame cutoff ${name}=${value}"
        ;;
      STAGE[123]_MEMORY_PROBE_ATTEMPT)
        [[ "${value}" =~ ^[a-z][a-z_]*$ ]] \
          || die "Invalid selected probe attempt ${name}=${value}"
        ;;
      *)
        die "Unexpected variable in selected config: ${name}"
        ;;
    esac
    count=$((count + 1))
  done <"${path}"
  (( count == 17 )) \
    || die "Expected 17 selected-config assignments, found ${count}."
  bash -n "${path}"
}

require_boolean DRY_RUN
require_positive_integer POLL_SECONDS
[[ "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+){5}$ ]] \
  || die "CUDA_VISIBLE_DEVICES must contain exactly six comma-separated GPU IDs."

for command_name in \
  awk bash date find flock mv pgrep ps sha256sum tr wc; do
  command -v "${command_name}" >/dev/null 2>&1 \
    || die "Missing required command: ${command_name}"
done
for required_file in \
  "${PLAN_ROOT}/PLAN.json" \
  "${PLAN_ROOT}/plan.jsonl" \
  "${EXTRACTION_PROFILE}" \
  "${PARALLEL_EXTRACTOR}" \
  "${CORE_EXTRACTOR}" \
  "${FINALIZER}" \
  "${CURRICULUM_BUILDER}" \
  "${PROBE_SCRIPT}" \
  "${TRAINING_LAUNCHER}" \
  "${TRAIN_SCRIPT}" \
  "${ACCELERATE_CONFIG}"; do
  require_nonempty_file "${required_file}"
done
[[ -x "${PYTHON}" ]] || die "Missing executable Python environment: ${PYTHON}"
[[ "${DATASET_ROOT}" == /* && "${JOB_ROOT}" == /* ]] \
  || die "DATASET_ROOT and JOB_ROOT must be absolute."
[[ "${PROBE_ROOT}" == "${JOB_ROOT}/"* ]] \
  || die "PROBE_ROOT must be a direct descendant of JOB_ROOT."
[[ "${OUTPUT_ROOT}" != "${RUN_ROOT}" ]] \
  || die "OUTPUT_ROOT and RUN_ROOT must be distinct."

if [[ "${DRY_RUN}" == "1" ]]; then
  DETECTED_EXTRACTOR_PID="$(find_extractor_parent || true)"
  printf '%s\n' \
    "dry_run=1; no extraction, finalization, probe, or training was launched" \
    "dataset_root=${DATASET_ROOT}" \
    "canonical_extraction_marker=${FULL_EXTRACTION}" \
    "receipt_root=${DATASET_ROOT}/.receipts" \
    "detected_extractor_parent=${DETECTED_EXTRACTOR_PID:-none}" \
    "curriculum_root=${CURRICULUM_ROOT}" \
    "probe_root=${PROBE_ROOT}" \
    "output_root=${OUTPUT_ROOT}" \
    "run_root=${RUN_ROOT}" \
    "job_root=${JOB_ROOT}"
  EXECUTE_PROBES=0 \
    DATASET_ROOT="${DATASET_ROOT}" \
    ARTIFACT_ROOT="${PROBE_ROOT}" \
    bash "${PROBE_SCRIPT}"
  exit 0
fi

mkdir -p "${JOB_ROOT}"
exec 8>"${LOCK_FILE}"
flock -n 8 || die "Another curriculum pipeline holds ${LOCK_FILE}."
for fresh_file in \
  "${PIPELINE_LOG}" \
  "${STATUS_FILE}" \
  "${PID_FILE}" \
  "${PROVENANCE_FILE}" \
  "${COMPLETION_FILE}" \
  "${FAILURE_FILE}"; do
  [[ ! -e "${fresh_file}" ]] \
    || die "Refusing to replace existing pipeline state: ${fresh_file}"
done

exec >"${PIPELINE_LOG}" 2>&1
write_atomic_lines \
  "${PID_FILE}" \
  "pipeline_pid=$$" \
  "started_at_utc=$(date -u +%FT%TZ)" \
  "script=${BASH_SOURCE[0]}"
write_status "INITIALIZING" "validating fresh artifact roots"
trap 'handle_error "$?" "${LINENO}" "${BASH_COMMAND}"' ERR
trap 'handle_signal INT' INT
trap 'handle_signal TERM' TERM
trap 'handle_signal HUP' HUP

for fresh_root in "${PROBE_ROOT}" "${OUTPUT_ROOT}" "${RUN_ROOT}"; do
  [[ ! -e "${fresh_root}" ]] \
    || die "Refusing to reuse artifact root: ${fresh_root}"
done

PLAN_MANIFEST_SHA256="$(sha256_file "${PLAN_ROOT}/PLAN.json")"
PLAN_JSONL_SHA256="$(sha256_file "${PLAN_ROOT}/plan.jsonl")"
EXTRACTION_PROFILE_SHA256="$(sha256_file "${EXTRACTION_PROFILE}")"
PARALLEL_EXTRACTOR_SHA256="$(sha256_file "${PARALLEL_EXTRACTOR}")"
CORE_EXTRACTOR_SHA256="$(sha256_file "${CORE_EXTRACTOR}")"
FINALIZER_SHA256="$(sha256_file "${FINALIZER}")"
CURRICULUM_BUILDER_SHA256="$(sha256_file "${CURRICULUM_BUILDER}")"
PROBE_SCRIPT_SHA256="$(sha256_file "${PROBE_SCRIPT}")"
TRAINING_LAUNCHER_SHA256="$(sha256_file "${TRAINING_LAUNCHER}")"
TRAIN_SCRIPT_SHA256="$(sha256_file "${TRAIN_SCRIPT}")"
ACCELERATE_CONFIG_SHA256="$(sha256_file "${ACCELERATE_CONFIG}")"

PROVENANCE_LINES=(
  "pipeline_schema_version=1"
  "started_at_utc=$(date -u +%FT%TZ)"
  "pipeline_pid=$$"
  "pipeline_script=${BASH_SOURCE[0]}"
  "pipeline_script_sha256=$(sha256_file "${BASH_SOURCE[0]}")"
  "dataset_root=${DATASET_ROOT}"
  "plan_root=${PLAN_ROOT}"
  "plan_manifest_sha256=${PLAN_MANIFEST_SHA256}"
  "plan_jsonl_sha256=${PLAN_JSONL_SHA256}"
  "extraction_profile=${EXTRACTION_PROFILE}"
  "extraction_profile_sha256=${EXTRACTION_PROFILE_SHA256}"
  "parallel_extractor_sha256=${PARALLEL_EXTRACTOR_SHA256}"
  "core_extractor_sha256=${CORE_EXTRACTOR_SHA256}"
  "finalizer_sha256=${FINALIZER_SHA256}"
  "curriculum_builder_sha256=${CURRICULUM_BUILDER_SHA256}"
  "probe_script_sha256=${PROBE_SCRIPT_SHA256}"
  "training_launcher_sha256=${TRAINING_LAUNCHER_SHA256}"
  "train_script_sha256=${TRAIN_SCRIPT_SHA256}"
  "accelerate_config_sha256=${ACCELERATE_CONFIG_SHA256}"
  "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
  "probe_root=${PROBE_ROOT}"
  "output_root=${OUTPUT_ROOT}"
  "run_root=${RUN_ROOT}"
)
write_atomic_lines "${PROVENANCE_FILE}" "${PROVENANCE_LINES[@]}"

EXPECTED_CLIPS="$(wc -l <"${PLAN_ROOT}/plan.jsonl")"
[[ "${EXPECTED_CLIPS}" == "5465" ]] \
  || die "Frozen plan row count drift: expected 5465, found ${EXPECTED_CLIPS}."

EXTRACTION_PID=""
if [[ ! -f "${FULL_EXTRACTION}" ]]; then
  EXTRACTION_PID="$(find_extractor_parent || true)"
  if [[ -z "${EXTRACTION_PID}" ]]; then
    sleep 2
    [[ -f "${FULL_EXTRACTION}" ]] \
      || die "Canonical extraction marker is absent and no live approved extractor parent was found."
  else
    add_provenance "watched_extractor_pid=${EXTRACTION_PID}"
    while [[ ! -f "${FULL_EXTRACTION}" ]]; do
      if ! kill -0 "${EXTRACTION_PID}" 2>/dev/null; then
        sleep 2
        [[ -f "${FULL_EXTRACTION}" ]] \
          || die "Extractor parent ${EXTRACTION_PID} died before canonical completion."
        break
      fi
      EXTRACTOR_STATE="$(
        ps -o stat= -p "${EXTRACTION_PID}" 2>/dev/null \
          | tr -d '[:space:]' || true
      )"
      [[ -n "${EXTRACTOR_STATE}" && "${EXTRACTOR_STATE}" != Z* ]] \
        || die "Extractor parent ${EXTRACTION_PID} became unavailable before canonical completion."
      RECEIPTS="$(receipt_count)"
      write_status \
        "WAITING_FOR_EXTRACTION" \
        "receipts=${RECEIPTS}/${EXPECTED_CLIPS}; extractor_pid=${EXTRACTION_PID}"
      printf '[%s] extraction receipts=%s/%s parent=%s\n' \
        "$(date -u +%FT%TZ)" "${RECEIPTS}" "${EXPECTED_CLIPS}" \
        "${EXTRACTION_PID}"
      sleep "${POLL_SECONDS}"
    done
  fi
fi

write_status "VERIFYING_EXTRACTION" "validating canonical frozen completion"
assert_sha256_file \
  "${PLAN_ROOT}/PLAN.json" "${PLAN_MANIFEST_SHA256}" "Frozen PLAN.json"
assert_sha256_file \
  "${PLAN_ROOT}/plan.jsonl" "${PLAN_JSONL_SHA256}" "Frozen plan rows"
assert_sha256_file \
  "${EXTRACTION_PROFILE}" "${EXTRACTION_PROFILE_SHA256}" "Extraction profile"
assert_sha256_file \
  "${PARALLEL_EXTRACTOR}" "${PARALLEL_EXTRACTOR_SHA256}" "Parallel extractor"
assert_sha256_file \
  "${CORE_EXTRACTOR}" "${CORE_EXTRACTOR_SHA256}" "Pinned core extractor"
"${PYTHON}" "${PARALLEL_EXTRACTOR}" \
  --profile "${EXTRACTION_PROFILE}" \
  --plan-root "${PLAN_ROOT}" \
  --workers 4
require_nonempty_file "${FULL_EXTRACTION}"
add_provenance "full_extraction_sha256=$(sha256_file "${FULL_EXTRACTION}")"
add_provenance "extraction_verified_at_utc=$(date -u +%FT%TZ)"

write_status "FINALIZING_HANDOFF" "rehashing media and enforcing 512x384/337f/batch1"
assert_sha256_file "${FINALIZER}" "${FINALIZER_SHA256}" "Dataset finalizer"
FINALIZER_ACTION="verify"
FINALIZER_EXTRA_ARGS=(--rehash-media)
if [[ ! -e "${HANDOFF}" ]]; then
  FINALIZER_ACTION="finalize"
  FINALIZER_EXTRA_ARGS=()
elif [[ ! -f "${HANDOFF}" ]]; then
  die "Existing training handoff is not a regular file: ${HANDOFF}"
fi
"${PYTHON}" "${FINALIZER}" \
  --action "${FINALIZER_ACTION}" \
  --dataset-root "${DATASET_ROOT}" \
  --training-width 512 \
  --training-height 384 \
  --training-num-frames 337 \
  --training-batch-size 1 \
  "${FINALIZER_EXTRA_ARGS[@]}"
require_nonempty_file "${HANDOFF}"
add_provenance "training_handoff_sha256=$(sha256_file "${HANDOFF}")"
add_provenance "handoff_verified_at_utc=$(date -u +%FT%TZ)"

write_status "BUILDING_CURRICULUM" "building or verifying cumulative <=121/<=161/<=337 views"
assert_sha256_file \
  "${CURRICULUM_BUILDER}" "${CURRICULUM_BUILDER_SHA256}" \
  "Curriculum builder"
if [[ ! -e "${CURRICULUM_ROOT}" ]]; then
  "${PYTHON}" "${CURRICULUM_BUILDER}" \
    --action build \
    --dataset-root "${DATASET_ROOT}"
elif [[ ! -d "${CURRICULUM_ROOT}" || ! -f "${CURRICULUM_MANIFEST}" ]]; then
  die "Refusing incomplete or unrecognized curriculum root: ${CURRICULUM_ROOT}"
fi
"${PYTHON}" "${CURRICULUM_BUILDER}" \
  --action verify \
  --dataset-root "${DATASET_ROOT}"
require_nonempty_file "${CURRICULUM_MANIFEST}"
add_provenance "curriculum_manifest_sha256=$(sha256_file "${CURRICULUM_MANIFEST}")"
add_provenance "curriculum_verified_at_utc=$(date -u +%FT%TZ)"

write_status "RUNNING_MEMORY_PROBES" "six GPUs; no production training before pass"
assert_sha256_file "${PROBE_SCRIPT}" "${PROBE_SCRIPT_SHA256}" "Memory probe"
assert_sha256_file "${TRAIN_SCRIPT}" "${TRAIN_SCRIPT_SHA256}" "Training script"
assert_sha256_file \
  "${ACCELERATE_CONFIG}" "${ACCELERATE_CONFIG_SHA256}" \
  "Accelerate configuration"
DATASET_ROOT="${DATASET_ROOT}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  PYTHON="${PYTHON}" \
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
  ARTIFACT_BASE="${JOB_ROOT}" \
  ARTIFACT_ROOT="${PROBE_ROOT}" \
  PROBE_RUN_ID="memory_probe_v1" \
  EXECUTE_PROBES=1 \
  bash "${PROBE_SCRIPT}"
validate_selected_config "${SELECTED_CONFIG}"
require_nonempty_file "${PROBE_RESULTS}"

set -a
# shellcheck disable=SC1090
source "${SELECTED_CONFIG}"
set +a
[[ "${CURRICULUM_MEMORY_PROBE_STATUS}" == "pass" ]] \
  || die "Six-GPU memory probe did not pass."
[[ "${RUN_NOISE_STAGES}" == "high low" ]] \
  || die "Selected noise-stage chain drifted after sourcing."
[[ "${RUN_CURRICULUM_STAGES}" == "121 161 337" ]] \
  || die "Selected curriculum-stage chain drifted after sourcing."
[[ "${CURRICULUM_MEMORY_PROBE_RESULTS}" == "${PROBE_RESULTS}" ]] \
  || die "Selected probe-results path drifted after sourcing."
add_provenance "probe_results_sha256=$(sha256_file "${PROBE_RESULTS}")"
add_provenance "selected_config_sha256=$(sha256_file "${SELECTED_CONFIG}")"
add_provenance "memory_probe_passed_at_utc=$(date -u +%FT%TZ)"

write_status "RUNNING_CURRICULUM_TRAINING" "high chain then independent low chain"
assert_sha256_file \
  "${TRAINING_LAUNCHER}" "${TRAINING_LAUNCHER_SHA256}" \
  "Production curriculum launcher"
assert_sha256_file \
  "${CURRICULUM_BUILDER}" "${CURRICULUM_BUILDER_SHA256}" \
  "Curriculum builder"
assert_sha256_file "${TRAIN_SCRIPT}" "${TRAIN_SCRIPT_SHA256}" "Training script"
assert_sha256_file \
  "${ACCELERATE_CONFIG}" "${ACCELERATE_CONFIG_SHA256}" \
  "Accelerate configuration"
DATASET_ROOT="${DATASET_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  PYTHON="${PYTHON}" \
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
  DRY_RUN=0 \
  bash "${TRAINING_LAUNCHER}"

for noise_stage in high low; do
  STAGE3_ROOT="${OUTPUT_ROOT}/${noise_stage}_noise/stage3_le337f"
  require_nonempty_file "${STAGE3_ROOT}/COMPLETED"
  [[ -L "${STAGE3_ROOT}/final.safetensors" ]] \
    || die "Missing final stage-3 checkpoint symlink: ${STAGE3_ROOT}/final.safetensors"
  require_nonempty_file "${STAGE3_ROOT}/final.safetensors"
  add_provenance \
    "${noise_stage}_stage3_final_sha256=$(sha256_file "${STAGE3_ROOT}/final.safetensors")"
done
add_provenance "training_completed_at_utc=$(date -u +%FT%TZ)"

write_atomic_lines \
  "${COMPLETION_FILE}" \
  "pipeline_complete=true" \
  "completed_at_utc=$(date -u +%FT%TZ)" \
  "pipeline_pid=$$" \
  "output_root=${OUTPUT_ROOT}" \
  "run_root=${RUN_ROOT}" \
  "high_stage3_final_sha256=$(sha256_file "${OUTPUT_ROOT}/high_noise/stage3_le337f/final.safetensors")" \
  "low_stage3_final_sha256=$(sha256_file "${OUTPUT_ROOT}/low_noise/stage3_le337f/final.safetensors")"
write_status "COMPLETED" "both high- and low-noise stage-3 checkpoints verified"
printf '[%s] curriculum pipeline completed successfully.\n' \
  "$(date -u +%FT%TZ)"
