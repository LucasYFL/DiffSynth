#!/usr/bin/env bash
set -Eeuo pipefail

# Continue the frozen FineBio v5 512x384 length-curriculum run strictly after
# the successful six-GPU memory-probe boundary.  This recovery entry point
# never extracts, finalizes, rebuilds curriculum data, or reruns a memory
# probe.  It preserves the failed predecessor job as evidence and starts
# production only in the predecessor's still-fresh output and run roots.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

readonly DRY_RUN="${DRY_RUN:-0}"
readonly CUDA_VISIBLE_DEVICES_FIXED="0,1,2,3,4,5"
readonly PYTHON="${REPO_ROOT}/.venv-biolab-wan/bin/python"
readonly ACCELERATE_CONFIG="${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml"
readonly FINALIZER="${REPO_ROOT}/examples/wanvideo/biolab_lora/finalize_finebio_atomic_phase_wan22_step2_v5_dataset.py"
readonly CURRICULUM_BUILDER="${REPO_ROOT}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_length_curriculum.py"
readonly TRAIN_SCRIPT="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
readonly TRAINING_LAUNCHER="${REPO_ROOT}/examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_lora.sh"

readonly DATASET_ROOT="/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
readonly CURRICULUM_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"
readonly OUTPUT_ROOT="${REPO_ROOT}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731"
readonly RUN_ROOT="${REPO_ROOT}/outputs/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731"

readonly PREDECESSOR_ROOT="/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731"
readonly PREDECESSOR_PROVENANCE="${PREDECESSOR_ROOT}/PIPELINE_PROVENANCE.txt"
readonly PREDECESSOR_STATUS="${PREDECESSOR_ROOT}/PIPELINE_STATUS"
readonly PREDECESSOR_FAILURE="${PREDECESSOR_ROOT}/PIPELINE_FAILED"
readonly PREDECESSOR_COMPLETION="${PREDECESSOR_ROOT}/PIPELINE_COMPLETED"
readonly PROBE_ROOT="${PREDECESSOR_ROOT}/memory_probe_v1"
readonly PROBE_RESULTS="${PROBE_ROOT}/probe_results.tsv"
readonly SELECTED_CONFIG="${PROBE_ROOT}/selected_config.env"
readonly PROBE_PROVENANCE="${PROBE_ROOT}/provenance.txt"

readonly RECOVERY_ROOT="${PREDECESSOR_ROOT}/recovery_after_probe_v1"
readonly RECOVERY_LOG="${RECOVERY_ROOT}/recovery.log"
readonly RECOVERY_PID="${RECOVERY_ROOT}/RECOVERY_PID"
readonly RECOVERY_STATUS="${RECOVERY_ROOT}/RECOVERY_STATUS"
readonly RECOVERY_PROVENANCE="${RECOVERY_ROOT}/RECOVERY_PROVENANCE.txt"
readonly RECOVERY_FAILURE="${RECOVERY_ROOT}/RECOVERY_FAILED"
readonly RECOVERY_COMPLETION="${RECOVERY_ROOT}/RECOVERY_COMPLETED"
readonly RECOVERY_LOCK="${RECOVERY_ROOT}/.recovery.lock"

# Frozen hashes from the completed predecessor boundary.
readonly EXPECTED_PREDECESSOR_PROVENANCE_SHA256="53adbf62f3c47d9b9b168dcaab6db8356f18f9e62385dc88c784a0787ffbcfc6"
readonly EXPECTED_PREDECESSOR_STATUS_SHA256="80299e42dc4ce549e841232477847e762ae98caba63363f0c6c5ff92981977dd"
readonly EXPECTED_PREDECESSOR_FAILURE_SHA256="ddd2ed27da2720577283d527bfc0524b294f604df5ff8c8329467374dbf6caf8"
readonly EXPECTED_PROBE_RESULTS_SHA256="61b05de11980cfc4f0520c57d32fea503a2d0b2c448f770f39a899e36d922935"
readonly EXPECTED_SELECTED_CONFIG_SHA256="bfa86484b6d8353f37ec0bf41bdee4c6c775b090c312936d7fc732cc9cdf98c0"
readonly EXPECTED_PROBE_PROVENANCE_SHA256="a4698e84ea53f805de7a4af91b65abb5471d67da240006da7a2414b041a5dbb6"
readonly EXPECTED_FULL_EXTRACTION_SHA256="30cf73da51c72db200953a975f393a302f49fab9822ed13814b232e72b8c719c"
readonly EXPECTED_TRAINING_HANDOFF_SHA256="f762c1a024d366e549c109948628c24aea53ed0de87742050ec819f0160063b4"
readonly EXPECTED_CURRICULUM_MANIFEST_SHA256="52fb3237bea8099f0b586fe0246e7024f6bebb4196628acd4a59d9c53c20a55b"
readonly EXPECTED_FINALIZER_SHA256="93ca45096f12afa8466c311fe44657b10bb99801f082e1e2a237fb49f8c53669"
readonly EXPECTED_CURRICULUM_BUILDER_SHA256="2c6ee6cf47a4b2c2def68ccd12b90c19a8c8927c0b7523bb535bef2917225f52"
readonly EXPECTED_PATCHED_LAUNCHER_SHA256="2f6d67d48d0a4407b2d85b22aaec0c4d0fdcde28aa2d89ad57b703f3c848b4c4"
readonly EXPECTED_FAILED_LAUNCHER_SHA256="b33ca4bb68e20e492d500ec14e8685c6c3a3e1c91d062d499444ad8864661fb1"
readonly EXPECTED_TRAIN_SCRIPT_SHA256="8e3d2a3ec7af7a517730a700f05f5b6f49ea873a98c3851f80a39fb6ebf9dff3"
readonly EXPECTED_ACCELERATE_CONFIG_SHA256="dd2b7f878123a4082c1071d62973b895d69f23ecda927e7a361bb054bbcd9e2d"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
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
    || die "${description} hash drift: expected ${expected}, found ${actual}: ${path}"
}

require_exact_line() {
  local path="$1"
  local expected="$2"
  grep -Fqx -- "${expected}" "${path}" \
    || die "Missing expected predecessor evidence in ${path}: ${expected}"
}

write_atomic_lines() {
  local destination="$1"
  shift
  local temporary="${destination}.tmp.$$"
  printf '%s\n' "$@" >"${temporary}"
  mv -- "${temporary}" "${destination}"
}

declare -a PROVENANCE_LINES=()

add_provenance() {
  PROVENANCE_LINES+=("$1")
  write_atomic_lines "${RECOVERY_PROVENANCE}" "${PROVENANCE_LINES[@]}"
}

write_status() {
  local state="$1"
  local detail="${2:-}"
  detail="${detail//$'\n'/ }"
  write_atomic_lines \
    "${RECOVERY_STATUS}" \
    "recovery_state=${state}" \
    "updated_at_utc=$(date -u +%FT%TZ)" \
    "recovery_pid=$$" \
    "detail=${detail}"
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
    "${RECOVERY_FAILURE}" \
    "failed_at_utc=$(date -u +%FT%TZ)" \
    "recovery_pid=$$" \
    "exit_status=${status}" \
    "line=${line}" \
    "command=${command//$'\n'/ }"
  printf '[%s] recovery FAILED at line %s (exit %s): %s\n' \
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
    "${RECOVERY_FAILURE}" \
    "failed_at_utc=$(date -u +%FT%TZ)" \
    "recovery_pid=$$" \
    "exit_status=${status}" \
    "signal=${signal}"
  printf '[%s] recovery interrupted by %s\n' \
    "$(date -u +%FT%TZ)" "${signal}" >&2
  exit "${status}"
}

validate_predecessor_evidence() {
  assert_sha256_file \
    "${PREDECESSOR_PROVENANCE}" \
    "${EXPECTED_PREDECESSOR_PROVENANCE_SHA256}" \
    "Predecessor provenance"
  assert_sha256_file \
    "${PREDECESSOR_STATUS}" \
    "${EXPECTED_PREDECESSOR_STATUS_SHA256}" \
    "Predecessor status"
  assert_sha256_file \
    "${PREDECESSOR_FAILURE}" \
    "${EXPECTED_PREDECESSOR_FAILURE_SHA256}" \
    "Predecessor failure"
  [[ ! -e "${PREDECESSOR_COMPLETION}" ]] \
    || die "Failed predecessor unexpectedly has a completion marker."

  require_exact_line "${PREDECESSOR_STATUS}" "pipeline_state=FAILED"
  require_exact_line "${PREDECESSOR_STATUS}" "pipeline_pid=1246303"
  require_exact_line "${PREDECESSOR_FAILURE}" "pipeline_pid=1246303"
  require_exact_line "${PREDECESSOR_FAILURE}" "exit_status=2"
  require_exact_line "${PREDECESSOR_FAILURE}" "line=560"
  require_exact_line \
    "${PREDECESSOR_FAILURE}" \
    'command=DATASET_ROOT="${DATASET_ROOT}" OUTPUT_ROOT="${OUTPUT_ROOT}" RUN_ROOT="${RUN_ROOT}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" PYTHON="${PYTHON}" ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" DRY_RUN=0 bash "${TRAINING_LAUNCHER}"'

  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "training_launcher_sha256=${EXPECTED_FAILED_LAUNCHER_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "full_extraction_sha256=${EXPECTED_FULL_EXTRACTION_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "training_handoff_sha256=${EXPECTED_TRAINING_HANDOFF_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "curriculum_manifest_sha256=${EXPECTED_CURRICULUM_MANIFEST_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "probe_results_sha256=${EXPECTED_PROBE_RESULTS_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "selected_config_sha256=${EXPECTED_SELECTED_CONFIG_SHA256}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "output_root=${OUTPUT_ROOT}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "run_root=${RUN_ROOT}"
  require_exact_line \
    "${PREDECESSOR_PROVENANCE}" \
    "memory_probe_passed_at_utc=2026-07-31T05:06:14Z"
}

validate_selected_config_file() {
  local path="$1"
  local line
  local name
  local value
  local count=0
  declare -A seen=()

  assert_sha256_file \
    "${path}" "${EXPECTED_SELECTED_CONFIG_SHA256}" "Selected probe config"
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ "${line}" == *=* ]] || die "Malformed selected-config line: ${line}"
    name="${line%%=*}"
    value="${line#*=}"
    [[ -z "${seen[${name}]:-}" ]] \
      || die "Duplicate selected-config variable: ${name}"
    seen["${name}"]=1
    case "${name}" in
      CURRICULUM_MEMORY_PROBE_STATUS)
        [[ "${value}" == "pass" ]] || die "Probe status is not pass."
        ;;
      CURRICULUM_MEMORY_HEADROOM_GATE_MIB)
        [[ "${value}" == "10240" ]] || die "Unexpected memory headroom gate."
        ;;
      CURRICULUM_MEMORY_PROBE_RESULTS)
        [[ "${value}" == "${PROBE_RESULTS}" ]] \
          || die "Probe-results path drift in selected config."
        ;;
      RUN_NOISE_STAGES)
        [[ "${value}" == 'high\ low' ]] || die "Unexpected noise-stage chain."
        ;;
      RUN_CURRICULUM_STAGES)
        [[ "${value}" == '121\ 161\ 337' ]] \
          || die "Unexpected curriculum-stage chain."
        ;;
      STAGE[123]_USE_GRADIENT_CHECKPOINTING)
        [[ "${value}" == "1" ]] \
          || die "Every selected stage must use gradient checkpointing."
        ;;
      STAGE[123]_USE_GRADIENT_CHECKPOINTING_OFFLOAD)
        [[ "${value}" == "0" ]] \
          || die "No selected stage may use CPU checkpoint offload."
        ;;
      STAGE[123]_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES)
        [[ "${value}" == "''" ]] \
          || die "Every selected offload cutoff must be explicitly empty."
        ;;
      STAGE[123]_MEMORY_PROBE_ATTEMPT)
        [[ "${value}" == "gc" ]] \
          || die "Every selected stage must come from its gc probe."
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

validate_probe_results() {
  assert_sha256_file \
    "${PROBE_RESULTS}" "${EXPECTED_PROBE_RESULTS_SHA256}" "Probe results"
  assert_sha256_file \
    "${PROBE_PROVENANCE}" \
    "${EXPECTED_PROBE_PROVENANCE_SHA256}" \
    "Probe provenance"
  "${PYTHON}" - "${PROBE_RESULTS}" "${PROBE_ROOT}" <<'PY'
import csv
import sys
from pathlib import Path

results_path = Path(sys.argv[1])
probe_root = Path(sys.argv[2])
with results_path.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))
if len(rows) != 5:
    raise SystemExit(f"expected 5 probe-result rows, found {len(rows)}")
keyed = {(row["stage"], row["attempt"]): row for row in rows}
if len(keyed) != len(rows):
    raise SystemExit("duplicate stage/attempt probe-result rows")

oom = keyed.get(("stage1", "no_gc"))
if oom is None:
    raise SystemExit("missing stage1 no-GC OOM probe")
for field, expected in {
    "gradient_checkpointing": "0",
    "activation_checkpoint_offload": "0",
    "exit_status": "1",
    "optimizer_steps": "0",
    "gate": "fail",
    "reason": "oom",
}.items():
    if oom[field] != expected:
        raise SystemExit(f"stage1 no_gc {field}: {oom[field]!r} != {expected!r}")

skipped = keyed.get(("stage2", "no_gc"))
if skipped is None or skipped["gate"] != "skipped":
    raise SystemExit("missing stage2 no-GC skipped result")

accepted = {
    ("stage1", "gc"): {
        "ceiling": "121",
        "max_frames": "121",
        "headroom": 77582,
        "warm": "none",
        "transition": "na",
    },
    ("stage2", "gc"): {
        "ceiling": "161",
        "max_frames": "161",
        "headroom": 71613,
        "warm": str(probe_root / "outputs/stage1_gc/step-2.safetensors"),
        "transition": "1",
    },
    ("stage3", "gc"): {
        "ceiling": "337",
        "max_frames": "333",
        "headroom": 46694,
        "warm": str(probe_root / "outputs/stage2_gc/step-2.safetensors"),
        "transition": "1",
    },
}
for key, expected in accepted.items():
    row = keyed.get(key)
    if row is None:
        raise SystemExit(f"missing accepted probe row {key}")
    exact = {
        "stage_ceiling": expected["ceiling"],
        "probe_max_frames": expected["max_frames"],
        "gradient_checkpointing": "1",
        "activation_checkpoint_offload": "0",
        "offload_min_frames": "none",
        "exit_status": "0",
        "optimizer_steps": "2",
        "gate": "pass",
        "reason": "accepted",
        "warm_start_checkpoint": expected["warm"],
        "transition_loaded": expected["transition"],
        "checkpoint_lora_keys": "800",
    }
    for field, value in exact.items():
        if row[field] != value:
            raise SystemExit(
                f"{key} {field}: {row[field]!r} != {value!r}"
            )
    headroom = int(row["worst_headroom_mib"])
    if headroom != expected["headroom"] or headroom < 10240:
        raise SystemExit(f"{key} unexpected headroom {headroom}")
PY
}

validate_frozen_dependencies() {
  assert_sha256_file \
    "${DATASET_ROOT}/FULL_EXTRACTION.json" \
    "${EXPECTED_FULL_EXTRACTION_SHA256}" \
    "Full extraction manifest"
  assert_sha256_file \
    "${DATASET_ROOT}/TRAINING_HANDOFF.json" \
    "${EXPECTED_TRAINING_HANDOFF_SHA256}" \
    "Training handoff"
  assert_sha256_file \
    "${CURRICULUM_ROOT}/CURRICULUM_MANIFEST.json" \
    "${EXPECTED_CURRICULUM_MANIFEST_SHA256}" \
    "Curriculum manifest"
  assert_sha256_file \
    "${FINALIZER}" "${EXPECTED_FINALIZER_SHA256}" "Finalizer"
  assert_sha256_file \
    "${CURRICULUM_BUILDER}" \
    "${EXPECTED_CURRICULUM_BUILDER_SHA256}" \
    "Curriculum builder"
  assert_sha256_file \
    "${TRAINING_LAUNCHER}" \
    "${EXPECTED_PATCHED_LAUNCHER_SHA256}" \
    "Patched production launcher"
  assert_sha256_file \
    "${TRAIN_SCRIPT}" "${EXPECTED_TRAIN_SCRIPT_SHA256}" "Training script"
  assert_sha256_file \
    "${ACCELERATE_CONFIG}" \
    "${EXPECTED_ACCELERATE_CONFIG_SHA256}" \
    "Accelerate config"
}

run_read_only_verifiers() {
  "${PYTHON}" "${FINALIZER}" \
    --action verify \
    --dataset-root "${DATASET_ROOT}" \
    --training-width 512 \
    --training-height 384 \
    --training-num-frames 337 \
    --training-batch-size 1
  "${PYTHON}" "${CURRICULUM_BUILDER}" \
    --action verify \
    --dataset-root "${DATASET_ROOT}"
}

load_and_validate_selected_environment() {
  set -a
  # shellcheck disable=SC1090
  source "${SELECTED_CONFIG}"
  set +a
  [[ "${CURRICULUM_MEMORY_PROBE_STATUS}" == "pass" ]] \
    || die "Sourced probe status is not pass."
  [[ "${CURRICULUM_MEMORY_HEADROOM_GATE_MIB}" == "10240" ]] \
    || die "Sourced probe headroom gate drifted."
  [[ "${CURRICULUM_MEMORY_PROBE_RESULTS}" == "${PROBE_RESULTS}" ]] \
    || die "Sourced probe-results path drifted."
  [[ "${RUN_NOISE_STAGES}" == "high low" ]] \
    || die "Sourced noise-stage chain drifted."
  [[ "${RUN_CURRICULUM_STAGES}" == "121 161 337" ]] \
    || die "Sourced curriculum-stage chain drifted."
  local stage_number
  local gc_name
  local offload_name
  local cutoff_name
  local attempt_name
  for stage_number in 1 2 3; do
    gc_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING"
    offload_name="STAGE${stage_number}_USE_GRADIENT_CHECKPOINTING_OFFLOAD"
    cutoff_name="STAGE${stage_number}_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES"
    attempt_name="STAGE${stage_number}_MEMORY_PROBE_ATTEMPT"
    [[ "${!gc_name}" == "1" && "${!offload_name}" == "0" ]] \
      || die "Sourced stage ${stage_number} memory policy drifted."
    [[ -z "${!cutoff_name}" && "${!attempt_name}" == "gc" ]] \
      || die "Sourced stage ${stage_number} cutoff or probe attempt drifted."
  done
}

assert_production_roots_fresh() {
  [[ ! -e "${OUTPUT_ROOT}" ]] \
    || die "Refusing pre-existing production output root: ${OUTPUT_ROOT}"
  [[ ! -e "${RUN_ROOT}" ]] \
    || die "Refusing pre-existing production run root: ${RUN_ROOT}"
}

run_launcher_dry_preflight() {
  local require_recovery_absent="${1:-1}"
  local output
  local policy_count
  local launcher_status
  output="$(
    env DATASET_ROOT="${DATASET_ROOT}" \
      OUTPUT_ROOT="${OUTPUT_ROOT}" \
      RUN_ROOT="${RUN_ROOT}" \
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_FIXED}" \
      PYTHON="${PYTHON}" \
      ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
      SAVE_STEPS=1000000 \
      SAVE_TRAINING_STATE_STEPS=250 \
      ENABLE_TENSORBOARD_LOG=0 \
      ENABLE_SWANLAB_LOG=0 \
      ENABLE_WANDB_LOG=0 \
      DRY_RUN=1 \
      bash "${TRAINING_LAUNCHER}"
  )" && launcher_status=0 || launcher_status=$?
  if [[ "${launcher_status}" != "0" ]]; then
    die \
      "Fixed production launcher dry run failed with status ${launcher_status}."
  fi
  policy_count="$(
    printf '%s\n' "${output}" \
      | grep -Fxc '  memory_policy=gc1_offload0_cutoffnone' \
      || true
  )"
  [[ "${policy_count}" == "6" ]] \
    || die "Fixed-launcher dry run emitted ${policy_count}, not 6, selected memory policies."
  local noise_stage
  local stage_number
  local frame_limit
  for noise_stage in high low; do
    for stage_number in 1 2 3; do
      case "${stage_number}" in
        1) frame_limit=121 ;;
        2) frame_limit=161 ;;
        3) frame_limit=337 ;;
      esac
      grep -Fqx \
        "dry_run_stage=${noise_stage}:stage${stage_number}:le${frame_limit}" \
        <<<"${output}" \
        || die "Fixed-launcher dry run omitted ${noise_stage} stage ${stage_number}."
    done
  done
  grep -Fqx \
    "dry_run=complete; no output, log, lock, provenance, or training artifact was created." \
    <<<"${output}" \
    || die "Fixed launcher did not report a side-effect-free dry run."
  assert_production_roots_fresh
  if [[ "${require_recovery_absent}" == "1" ]]; then
    [[ ! -e "${RECOVERY_ROOT}" ]] \
      || die "Recovery dry run unexpectedly created ${RECOVERY_ROOT}."
  fi
  printf '%s\n' "${output}"
}

assert_gpus_idle() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required."
  local pids
  pids="$(
    nvidia-smi \
      --query-compute-apps=pid \
      --format=csv,noheader,nounits \
      | awk 'NF {print $1}'
  )"
  [[ -z "${pids}" ]] \
    || die "Refusing production launch while GPU compute processes are active: ${pids//$'\n'/,}"
}

assert_completed_stage() {
  local noise_stage="$1"
  local stage_number="$2"
  local frame_limit="$3"
  local expected_steps="$4"
  local stage_root="${OUTPUT_ROOT}/${noise_stage}_noise/stage${stage_number}_le${frame_limit}f"
  local completion="${stage_root}/COMPLETED"
  local final_link="${stage_root}/final.safetensors"
  local checksum_file="${stage_root}/final.safetensors.sha256"
  local expected_checkpoint="step-${expected_steps}.safetensors"
  local actual_target
  local actual_sha
  local recorded_sha

  require_nonempty_file "${completion}"
  [[ -L "${final_link}" ]] \
    || die "Missing final checkpoint symlink: ${final_link}"
  require_nonempty_file "${final_link}"
  require_nonempty_file "${checksum_file}"
  actual_target="$(readlink -- "${final_link}")"
  [[ "${actual_target}" == "${expected_checkpoint}" ]] \
    || die "Unexpected final target in ${final_link}: ${actual_target}"
  [[ "${actual_target}" != */* ]] \
    || die "Final checkpoint link must remain inside its stage: ${final_link}"
  require_nonempty_file "${stage_root}/${actual_target}"
  actual_sha="$(sha256_file "${final_link}")"
  recorded_sha="$(awk 'NR == 1 {print $1}' "${checksum_file}")"
  [[ "${actual_sha}" == "${recorded_sha}" ]] \
    || die "Final checkpoint checksum drift: ${final_link}"
  require_exact_line "${completion}" "noise_stage=${noise_stage}"
  require_exact_line "${completion}" "curriculum_stage=${stage_number}"
  require_exact_line "${completion}" "curriculum_max_frames=${frame_limit}"
  require_exact_line "${completion}" "optimizer_steps=${expected_steps}"
  require_exact_line "${completion}" "final_checkpoint=${expected_checkpoint}"
  require_exact_line "${completion}" "final_checkpoint_sha256=${actual_sha}"
  printf '%s\n' "${actual_sha}"
}

for command_name in \
  awk bash date env flock grep mv nvidia-smi readlink realpath sha256sum; do
  command -v "${command_name}" >/dev/null 2>&1 \
    || die "Missing required command: ${command_name}"
done
[[ "${DRY_RUN}" == "0" || "${DRY_RUN}" == "1" ]] \
  || die "DRY_RUN must be 0 or 1; got ${DRY_RUN}."
[[ -x "${PYTHON}" ]] || die "Python environment is not executable: ${PYTHON}"
bash -n "${TRAINING_LAUNCHER}"

validate_predecessor_evidence
validate_selected_config_file "${SELECTED_CONFIG}"
validate_probe_results
validate_frozen_dependencies
load_and_validate_selected_environment
assert_production_roots_fresh

if [[ "${DRY_RUN}" == "1" ]]; then
  run_read_only_verifiers
  run_launcher_dry_preflight
  printf '%s\n' \
    "recovery_dry_run=complete" \
    "predecessor_preserved=${PREDECESSOR_ROOT}" \
    "recovery_root_not_created=${RECOVERY_ROOT}" \
    "production_roots_remain_fresh=true"
  exit 0
fi

[[ ! -e "${RECOVERY_ROOT}" ]] \
  || die "Refusing to replace existing recovery root: ${RECOVERY_ROOT}"
mkdir -- "${RECOVERY_ROOT}"
log_temporary="${RECOVERY_LOG}.tmp.$$"
: >"${log_temporary}"
mv -- "${log_temporary}" "${RECOVERY_LOG}"
exec >>"${RECOVERY_LOG}" 2>&1
exec 9>"${RECOVERY_LOCK}"
flock -n 9 || die "Another recovery process holds ${RECOVERY_LOCK}."

write_atomic_lines \
  "${RECOVERY_PID}" \
  "recovery_pid=$$" \
  "started_at_utc=$(date -u +%FT%TZ)" \
  "script=${BASH_SOURCE[0]}"
write_status "INITIALIZING" "validating pinned post-probe continuation boundary"
trap 'handle_error "$?" "${LINENO}" "${BASH_COMMAND}"' ERR
trap 'handle_signal INT' INT
trap 'handle_signal TERM' TERM
trap 'handle_signal HUP' HUP

PROVENANCE_LINES=(
  "recovery_schema_version=1"
  "started_at_utc=$(date -u +%FT%TZ)"
  "recovery_pid=$$"
  "recovery_script=${BASH_SOURCE[0]}"
  "recovery_script_sha256=$(sha256_file "${BASH_SOURCE[0]}")"
  "continuation_boundary=after_successful_memory_probes_before_production_launcher"
  "predecessor_root=${PREDECESSOR_ROOT}"
  "predecessor_provenance_sha256=${EXPECTED_PREDECESSOR_PROVENANCE_SHA256}"
  "predecessor_status_sha256=${EXPECTED_PREDECESSOR_STATUS_SHA256}"
  "predecessor_failure_sha256=${EXPECTED_PREDECESSOR_FAILURE_SHA256}"
  "probe_results_sha256=${EXPECTED_PROBE_RESULTS_SHA256}"
  "selected_config_sha256=${EXPECTED_SELECTED_CONFIG_SHA256}"
  "probe_provenance_sha256=${EXPECTED_PROBE_PROVENANCE_SHA256}"
  "full_extraction_sha256=${EXPECTED_FULL_EXTRACTION_SHA256}"
  "training_handoff_sha256=${EXPECTED_TRAINING_HANDOFF_SHA256}"
  "curriculum_manifest_sha256=${EXPECTED_CURRICULUM_MANIFEST_SHA256}"
  "finalizer_sha256=${EXPECTED_FINALIZER_SHA256}"
  "curriculum_builder_sha256=${EXPECTED_CURRICULUM_BUILDER_SHA256}"
  "failed_launcher_sha256=${EXPECTED_FAILED_LAUNCHER_SHA256}"
  "patched_launcher_sha256=${EXPECTED_PATCHED_LAUNCHER_SHA256}"
  "train_script_sha256=${EXPECTED_TRAIN_SCRIPT_SHA256}"
  "accelerate_config_sha256=${EXPECTED_ACCELERATE_CONFIG_SHA256}"
  "dataset_root=${DATASET_ROOT}"
  "output_root=${OUTPUT_ROOT}"
  "run_root=${RUN_ROOT}"
  "cuda_visible_devices=${CUDA_VISIBLE_DEVICES_FIXED}"
  "rerun_extraction=false"
  "rerun_finalization=false"
  "rerun_memory_probes=false"
)
write_atomic_lines "${RECOVERY_PROVENANCE}" "${PROVENANCE_LINES[@]}"

write_status "VERIFYING_FROZEN_INPUTS" "read-only handoff and curriculum verification"
validate_predecessor_evidence
validate_selected_config_file "${SELECTED_CONFIG}"
validate_probe_results
validate_frozen_dependencies
run_read_only_verifiers
assert_production_roots_fresh
assert_gpus_idle
run_launcher_dry_preflight 0 >/dev/null
add_provenance "prelaunch_verification_completed_at_utc=$(date -u +%FT%TZ)"

write_status "RUNNING_CURRICULUM_TRAINING" "high chain then independent low chain"
assert_production_roots_fresh
# Revalidate the delayed preflight inputs at the last possible boundary.  The
# selected config is sourced again so the child receives only the pinned probe
# policy, including its deliberately empty offload cutoffs.
validate_frozen_dependencies
validate_selected_config_file "${SELECTED_CONFIG}"
load_and_validate_selected_environment
env DATASET_ROOT="${DATASET_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_FIXED}" \
  PYTHON="${PYTHON}" \
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
  SAVE_STEPS=1000000 \
  SAVE_TRAINING_STATE_STEPS=250 \
  ENABLE_TENSORBOARD_LOG=0 \
  ENABLE_SWANLAB_LOG=0 \
  ENABLE_WANDB_LOG=0 \
  DRY_RUN=0 \
  bash "${TRAINING_LAUNCHER}"

write_status "VERIFYING_COMPLETION" "checking all six stage commits and final symlinks"
run_read_only_verifiers
assert_sha256_file \
  "${TRAINING_LAUNCHER}" \
  "${EXPECTED_PATCHED_LAUNCHER_SHA256}" \
  "Patched production launcher"
assert_sha256_file \
  "${TRAIN_SCRIPT}" "${EXPECTED_TRAIN_SCRIPT_SHA256}" "Training script"

high_stage3_sha=""
low_stage3_sha=""
for noise_stage in high low; do
  for stage_spec in "1 121 259" "2 161 637" "3 337 816"; do
    read -r stage_number frame_limit expected_steps <<<"${stage_spec}"
    stage_sha="$(
      assert_completed_stage \
        "${noise_stage}" "${stage_number}" "${frame_limit}" "${expected_steps}"
    )"
    add_provenance \
      "${noise_stage}_stage${stage_number}_final_sha256=${stage_sha}"
    if [[ "${stage_number}" == "3" ]]; then
      if [[ "${noise_stage}" == "high" ]]; then
        high_stage3_sha="${stage_sha}"
      else
        low_stage3_sha="${stage_sha}"
      fi
    fi
  done
done
[[ -n "${high_stage3_sha}" && -n "${low_stage3_sha}" ]] \
  || die "Both stage-3 final hashes are required."
add_provenance "training_completed_at_utc=$(date -u +%FT%TZ)"

write_atomic_lines \
  "${RECOVERY_COMPLETION}" \
  "recovery_complete=true" \
  "completed_at_utc=$(date -u +%FT%TZ)" \
  "recovery_pid=$$" \
  "predecessor_root=${PREDECESSOR_ROOT}" \
  "output_root=${OUTPUT_ROOT}" \
  "run_root=${RUN_ROOT}" \
  "verified_stage_completions=6" \
  "high_stage3_final_sha256=${high_stage3_sha}" \
  "low_stage3_final_sha256=${low_stage3_sha}" \
  "recovery_provenance_sha256=$(sha256_file "${RECOVERY_PROVENANCE}")"
write_status "COMPLETED" "all six curriculum stages and both stage-3 finals verified"
printf '[%s] post-probe curriculum recovery completed successfully.\n' \
  "$(date -u +%FT%TZ)"
