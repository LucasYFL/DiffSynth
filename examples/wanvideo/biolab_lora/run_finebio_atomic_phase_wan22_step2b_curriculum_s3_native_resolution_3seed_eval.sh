#!/usr/bin/env bash
set -euo pipefail

REPO="/workspace/yifu/code/DiffSynth"
PYTHON="${PYTHON:-${REPO}/.venv-biolab-wan/bin/python}"
DRIVER="${DRIVER:-${REPO}/examples/wanvideo/biolab_lora/generate_finebio_atomic_phase_wan22_base.py}"
BUILDER="${BUILDER:-${REPO}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_comparison.py}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/outputs/finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_legacy_native_eval_20260801}"
CURRICULUM_ROOT="${REPO}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731"
DATASET_ROOT="/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
CURRICULUM_METADATA_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"
DIRECT_RESUME_ROOT="/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/resume_low_s3_from_step500_v1"
HIGH_STAGE_DIR="${CURRICULUM_ROOT}/high_noise/stage3_le337f"
LOW_STAGE_DIR="${CURRICULUM_ROOT}/low_noise/stage3_le337f"
HIGH_LORA="${HIGH_STAGE_DIR}/step-816.safetensors"
LOW_LORA="${LOW_STAGE_DIR}/step-816.safetensors"
GPUS=(0 1 2 3 4 5)
OFFSETS=(0 1 2)
RANKS=(0 1 0 1 0 1)
ROW_OFFSETS=(0 0 1 1 2 2)
VRAM_LIMIT="${WAN_VRAM_LIMIT_GB:-80}"
MAX_INITIAL_GPU_MEMORY_MIB="${WAN_MAX_INITIAL_GPU_MEMORY_MIB:-2048}"
PREFLIGHT_ONLY=0

die() { printf '%s\n' "$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
Usage: run_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_3seed_eval.sh [--preflight-only]

Without arguments, generate the frozen 20-condition x 3-seed curriculum-S3 arm,
verify it, and build the five-arm native-resolution report. --preflight-only
performs every checkpoint, archive, output-root, dependency, and GPU-idle check
without creating the output root or launching inference.
EOF
}

while (( $# )); do
  case "$1" in
    --preflight-only) PREFLIGHT_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
  shift
done

for command_name in nvidia-smi ffmpeg ffprobe sha256sum flock awk sort find; do
  command -v "${command_name}" >/dev/null 2>&1 ||
    die "Missing required command: ${command_name}"
done
for path in "${PYTHON}" "${DRIVER}" "${BUILDER}"; do
  [[ -f "${path}" ]] || die "Missing required file: ${path}"
done
[[ -x "${PYTHON}" ]] || die "Python is not executable: ${PYTHON}"

marker_value() {
  local marker="$1" key="$2"
  awk -F= -v wanted="${key}" '$1 == wanted {print substr($0, index($0, "=") + 1); found=1} END {if (!found) exit 1}' "${marker}"
}

validate_stage() {
  local stage_dir="$1" expected_noise="$2"
  local predecessor_dir
  predecessor_dir="$(dirname "${stage_dir}")/stage2_le161f"
  local marker="${stage_dir}/COMPLETED"
  local sidecar="${stage_dir}/final.safetensors.sha256"
  local checkpoint="${stage_dir}/step-816.safetensors"
  local predecessor_marker="${predecessor_dir}/COMPLETED"
  local predecessor_sidecar="${predecessor_dir}/final.safetensors.sha256"
  local predecessor_checkpoint="${predecessor_dir}/step-637.safetensors"
  local sidecar_hash sidecar_name sidecar_extra marker_hash actual_hash
  local predecessor_sidecar_hash predecessor_sidecar_name predecessor_sidecar_extra
  local predecessor_marker_hash predecessor_actual_hash

  for path in "${marker}" "${sidecar}" "${checkpoint}" "${stage_dir}/training_args.json" \
      "${predecessor_marker}" "${predecessor_sidecar}" "${predecessor_checkpoint}"; do
    [[ -f "${path}" ]] || die "Incomplete curriculum S3 ${expected_noise} expert: missing ${path}"
  done
  [[ "$(marker_value "${predecessor_marker}" completion_version)" == 1 &&
     "$(marker_value "${predecessor_marker}" noise_stage)" == "${expected_noise}" &&
     "$(marker_value "${predecessor_marker}" curriculum_stage)" == 2 &&
     "$(marker_value "${predecessor_marker}" curriculum_max_frames)" == 161 &&
     "$(marker_value "${predecessor_marker}" optimizer_steps)" == 637 &&
     "$(marker_value "${predecessor_marker}" final_checkpoint)" == step-637.safetensors ]] ||
    die "${predecessor_marker}: invalid S2 predecessor completion lineage"
  predecessor_marker_hash="$(marker_value "${predecessor_marker}" final_checkpoint_sha256)"
  read -r predecessor_sidecar_hash predecessor_sidecar_name predecessor_sidecar_extra <"${predecessor_sidecar}" ||
    die "Cannot parse ${predecessor_sidecar}"
  predecessor_actual_hash="$(sha256sum "${predecessor_checkpoint}" | awk '{print $1}')"
  [[ "${predecessor_actual_hash}" == "${predecessor_marker_hash}" &&
     "${predecessor_actual_hash}" == "${predecessor_sidecar_hash}" &&
     "${predecessor_sidecar_name}" == step-637.safetensors &&
     -z "${predecessor_sidecar_extra:-}" ]] ||
    die "${expected_noise} S2 predecessor checkpoint SHA/provenance mismatch"
  [[ "$(marker_value "${marker}" completion_version)" == 1 ]] ||
    die "${marker}: completion_version is not 1"
  [[ "$(marker_value "${marker}" noise_stage)" == "${expected_noise}" ]] ||
    die "${marker}: noise_stage mismatch"
  [[ "$(marker_value "${marker}" curriculum_stage)" == 3 ]] ||
    die "${marker}: curriculum_stage is not 3"
  [[ "$(marker_value "${marker}" curriculum_max_frames)" == 337 ]] ||
    die "${marker}: curriculum_max_frames is not 337"
  [[ "$(marker_value "${marker}" optimizer_steps)" == 816 ]] ||
    die "${marker}: optimizer_steps is not 816"
  [[ "$(marker_value "${marker}" final_checkpoint)" == step-816.safetensors ]] ||
    die "${marker}: final_checkpoint is not step-816.safetensors"
  [[ "$(marker_value "${marker}" latest_training_state)" == training_state-step-816 ]] ||
    die "${marker}: latest_training_state is not training_state-step-816"
  [[ "$(marker_value "${marker}" warm_start_checkpoint_sha256)" == "${predecessor_actual_hash}" ]] ||
    die "${marker}: S3 warm-start SHA does not bind its S2 predecessor"

  marker_hash="$(marker_value "${marker}" final_checkpoint_sha256)"
  [[ "${marker_hash}" =~ ^[0-9a-f]{64}$ ]] ||
    die "${marker}: malformed final_checkpoint_sha256"
  read -r sidecar_hash sidecar_name sidecar_extra <"${sidecar}" ||
    die "Cannot parse ${sidecar}"
  [[ "${sidecar_hash}" =~ ^[0-9a-f]{64}$ &&
     "${sidecar_name}" == step-816.safetensors && -z "${sidecar_extra:-}" ]] ||
    die "${sidecar}: expected exactly '<sha256>  step-816.safetensors'"
  actual_hash="$(sha256sum "${checkpoint}" | awk '{print $1}')"
  [[ "${actual_hash}" == "${marker_hash}" && "${actual_hash}" == "${sidecar_hash}" ]] ||
    die "${expected_noise} S3 checkpoint SHA mismatch: actual=${actual_hash}, marker=${marker_hash}, sidecar=${sidecar_hash}"

  "${PYTHON}" - "${stage_dir}/training_args.json" "${expected_noise}" \
    "${stage_dir}" "${predecessor_dir}" "${CURRICULUM_METADATA_ROOT}" <<'PY'
import json, sys
from pathlib import Path

path, expected_noise = Path(sys.argv[1]), sys.argv[2]
stage_dir, predecessor_dir, metadata_root = map(Path, sys.argv[3:])
args = json.loads(path.read_text(encoding="utf-8"))
model_paths = (
    f"Wan-AI/Wan2.2-I2V-A14B:{expected_noise}_noise_model/"
    "diffusion_pytorch_model*.safetensors,"
    "Wan-AI/Wan2.2-I2V-A14B:models_t5_umt5-xxl-enc-bf16.pth,"
    "Wan-AI/Wan2.2-I2V-A14B:Wan2.1_VAE.pth"
)
boundaries = (0.0, 0.358) if expected_noise == "high" else (0.358, 1.0)
expected = {
    "width": 512,
    "height": 384,
    "num_frames": 337,
    "lora_rank": 128,
    "lora_alpha": 128,
    "frame_bucketed_sampling": True,
    "model_id_with_origin_paths": model_paths,
    "min_timestep_boundary": boundaries[0],
    "max_timestep_boundary": boundaries[1],
    "dataset_metadata_path": str(metadata_root / "metadata_train_le337.csv"),
    "validation_dataset_metadata_path": str(
        metadata_root / "metadata_validation_fixed48.csv"
    ),
    "lora_checkpoint": str(predecessor_dir / "final.safetensors"),
    "output_path": str(stage_dir),
}
bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
if bad:
    raise SystemExit(f"{path}: curriculum S3 training-argument mismatch: {bad}")
PY
}

validate_stage "${HIGH_STAGE_DIR}" high
validate_stage "${LOW_STAGE_DIR}" low

RESUME_COMPLETED="${DIRECT_RESUME_ROOT}/RESUME_COMPLETED"
RESUME_STATUS="${DIRECT_RESUME_ROOT}/RESUME_STATUS"
[[ -f "${RESUME_COMPLETED}" && ! -s "${RESUME_COMPLETED}" ]] ||
  die "Direct low-S3 resume is not authoritatively complete: ${RESUME_COMPLETED} must exist and be empty"
[[ -f "${RESUME_STATUS}" ]] || die "Missing direct-resume status: ${RESUME_STATUS}"
"${PYTHON}" - "${RESUME_STATUS}" <<'PY'
import re, sys
from pathlib import Path

path = Path(sys.argv[1])
rows = path.read_text(encoding="utf-8").splitlines()
parsed = {}
for row in rows:
    if row.count("=") != 1:
        raise SystemExit(f"{path}: malformed row: {row!r}")
    key, value = row.split("=", 1)
    if not key or key in parsed:
        raise SystemExit(f"{path}: duplicate/empty key: {key!r}")
    parsed[key] = value
expected_keys = {"resume_state", "updated_at_utc", "resume_from_step", "final_step"}
if set(parsed) != expected_keys:
    raise SystemExit(f"{path}: expected exactly {sorted(expected_keys)}, got {sorted(parsed)}")
expected = {"resume_state": "COMPLETED", "resume_from_step": "500", "final_step": "816"}
bad = {key: (parsed.get(key), value) for key, value in expected.items() if parsed.get(key) != value}
if bad or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", parsed["updated_at_utc"]):
    raise SystemExit(f"{path}: invalid direct-resume completion: mismatches={bad}")
PY

HIGH_METADATA_SHA="$(marker_value "${HIGH_STAGE_DIR}/COMPLETED" metadata_sha256)"
LOW_METADATA_SHA="$(marker_value "${LOW_STAGE_DIR}/COMPLETED" metadata_sha256)"
HIGH_VALIDATION_SHA="$(marker_value "${HIGH_STAGE_DIR}/COMPLETED" validation_metadata_sha256)"
LOW_VALIDATION_SHA="$(marker_value "${LOW_STAGE_DIR}/COMPLETED" validation_metadata_sha256)"
[[ "${HIGH_METADATA_SHA}" == "${LOW_METADATA_SHA}" ]] ||
  die "High/low S3 metadata SHA mismatch"
[[ "${HIGH_VALIDATION_SHA}" == "${LOW_VALIDATION_SHA}" ]] ||
  die "High/low S3 validation metadata SHA mismatch"

HIGH_SHA256="$(sha256sum "${HIGH_LORA}" | awk '{print $1}')"
LOW_SHA256="$(sha256sum "${LOW_LORA}" | awk '{print $1}')"

ARCHIVED_HISTORICAL="${REPO}/outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728"
ARCHIVED_STEP2="${REPO}/outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730"
for root in "${ARCHIVED_HISTORICAL}" "${ARCHIVED_STEP2}"; do
  [[ -f "${root}/status/overall.status" ]] || die "Missing archived status: ${root}"
  [[ "$(tr -d '[:space:]' <"${root}/status/overall.status")" == complete ]] ||
    die "Archived comparison is not complete: ${root}"
  [[ -f "${root}/report_verification.json" ]] ||
    die "Missing archived verification: ${root}"
done
"${PYTHON}" "${BUILDER}" --audit-existing-sources >/dev/null ||
  die "Full archived-source audit failed"

if [[ -e "${OUTPUT_ROOT}" ]]; then
  [[ -d "${OUTPUT_ROOT}" ]] || die "Output root is not a directory: ${OUTPUT_ROOT}"
  unexpected="$({
    find "${OUTPUT_ROOT}" -mindepth 1 -maxdepth 1 \
      ! -name logs ! -name status ! -name launch_matrix.tsv \
      ! -name checkpoint_sha256.tsv ! -name index.html \
      ! -name review_manifest.json ! -name report_verification.json \
      ! -name curriculum_s3_512 -print -quit
  } || true)"
  [[ -z "${unexpected}" ]] ||
    die "Refusing output root with unexpected content: ${unexpected}"
fi

assert_gpu_idle() {
  local used_mib
  used_mib="$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)"
  (( used_mib <= MAX_INITIAL_GPU_MEMORY_MIB )) || {
    printf 'GPU %s is using %s MiB; refusing to launch\n' "$1" "${used_mib}" >&2
    return 1
  }
}
for gpu in "${GPUS[@]}"; do
  assert_gpu_idle "${gpu}" || die "Initial GPU idle check failed"
done

if (( PREFLIGHT_ONLY )); then
  printf 'Preflight passed; no output directory was created and no inference was launched.\n'
  printf 'Curriculum S3 high SHA256: %s\n' "${HIGH_SHA256}"
  printf 'Curriculum S3 low SHA256:  %s\n' "${LOW_SHA256}"
  exit 0
fi

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/status"
exec 9>"${OUTPUT_ROOT}/status/launcher.lock"
flock -n 9 || die "Another launcher holds ${OUTPUT_ROOT}/status/launcher.lock"

export DIFFSYNTH_MODEL_BASE_PATH="${REPO}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

{
  printf 'sha256\tpath\n'
  printf '%s\t%s\n' "${HIGH_SHA256}" "${HIGH_LORA}"
  printf '%s\t%s\n' "${LOW_SHA256}" "${LOW_LORA}"
} >"${OUTPUT_ROOT}/checkpoint_sha256.tsv"

{
  printf 'variant\tseed_offset\trank\tworld_size\tgpu\twidth\theight\tconditioning_policy\ttile_size\ttile_stride\tframewise_decoding\tsteps\tcfg\tboundary\tsigma_shift\tquality\thigh_lora\tlow_lora\toutput\n'
  for row in "${!RANKS[@]}"; do
    offset="${ROW_OFFSETS[row]}"
    printf 'curriculum_s3_512\t%s\t%s\t2\t%s\t512\t384\tstretch\t30,52\t15,26\tfalse\t40\t3.5\t0.9\t5\t9\t%s\t%s\t%s/curriculum_s3_512/seed_offset_%02d\n' \
      "${offset}" "${RANKS[row]}" "${GPUS[row]}" \
      "${HIGH_LORA}" "${LOW_LORA}" "${OUTPUT_ROOT}" "${offset}"
  done
} >"${OUTPUT_ROOT}/launch_matrix.tsv"

driver_common=(
  --width 512 --height 384 --world-size 2 --vram-limit "${VRAM_LIMIT}"
  --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9
  --sigma-shift 5 --quality 9 --conditioning-policy stretch
  --tile-size 30,52 --tile-stride 15,26
  --lora-high-path "${HIGH_LORA}" --lora-low-path "${LOW_LORA}" --lora-alpha 1.0
)

validate_config() {
  local output="$1" offset="$2"
  "${PYTHON}" - "${output}/generation_config.json" "${offset}" \
    "${HIGH_LORA}" "${LOW_LORA}" <<'PY'
import json, sys
from pathlib import Path

path, offset, high, low = Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]
config = json.loads(path.read_text(encoding="utf-8"))
expected = {
    "width": 512, "height": 384, "save_fps": 16.0,
    "cfg_scale": 3.5, "switch_dit_boundary": 0.9,
    "num_inference_steps": 40, "sigma_shift": 5.0, "quality": 9,
    "conditioning_image_policy": "stretch", "tile_size": [30, 52],
    "tile_stride": [15, 26], "framewise_decoding": False,
}
generation = config.get("generation")
bad = {key: (generation.get(key) if isinstance(generation, dict) else None, value)
       for key, value in expected.items()
       if not isinstance(generation, dict) or generation.get(key) != value}
if bad:
    raise SystemExit(f"{path}: generation mismatch: {bad}")
seed = config.get("seed_protocol")
if not isinstance(seed, dict) or seed.get("offset") != offset:
    raise SystemExit(f"{path}: seed-offset mismatch")
expected_lora = {
    "high_noise": str(Path(high).expanduser().resolve()),
    "low_noise": str(Path(low).expanduser().resolve()),
    "alpha": 1.0,
}
if config.get("lora") != expected_lora:
    raise SystemExit(f"{path}: LoRA mismatch")
PY
}

verify_batch() {
  local output="$1" offset="$2"
  validate_config "${output}" "${offset}"
  "${PYTHON}" "${DRIVER}" --action verify --output "${output}" \
    --seed-offset "${offset}" "${driver_common[@]}"
}

batch_is_complete() {
  local output="$1" offset="$2"
  [[ -f "${output}/GENERATION_COMPLETE.json" &&
     -f "${output}/verification.json" &&
     -f "${output}/generation_config.json" &&
     -f "${output}/manifest.json" ]] || return 1
  verify_batch "${output}" "${offset}"
}

declare -a ACTIVE_OFFSETS=() PIDS=() PID_LABELS=()
runner_log="${OUTPUT_ROOT}/logs/runner.log"
runner_log_message() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" >>"${runner_log}"; }

terminate_children() {
  trap - INT TERM
  for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
  wait "${PIDS[@]:-}" 2>/dev/null || true
  printf '%s\n' interrupted >"${OUTPUT_ROOT}/status/overall.status"
  runner_log_message "runner interrupted"
  exit 130
}
trap terminate_children INT TERM
printf '%s\n' "$$" >"${OUTPUT_ROOT}/status/launcher.pid"
printf '%s\n' running >"${OUTPUT_ROOT}/status/overall.status"
runner_log_message "runner started"

for offset in "${OFFSETS[@]}"; do
  seed_label="$(printf 'seed_offset_%02d' "${offset}")"
  output="${OUTPUT_ROOT}/curriculum_s3_512/${seed_label}"
  batch_status="${OUTPUT_ROOT}/status/curriculum_s3_512_${seed_label}.status"
  log="${OUTPUT_ROOT}/logs/curriculum_s3_512_${seed_label}.log"
  if batch_is_complete "${output}" "${offset}" >>"${log}" 2>&1; then
    printf '%s\n' complete >"${batch_status}"
  elif [[ -e "${output}" ]]; then
    printf '%s\n' refused-incomplete >"${batch_status}"
    printf '%s\n' refused-incomplete >"${OUTPUT_ROOT}/status/overall.status"
    die "Refusing incomplete pre-existing batch: ${output}"
  else
    printf '%s\n' preparing >"${batch_status}"
    if "${PYTHON}" "${DRIVER}" --action prepare --output "${output}" \
        --seed-offset "${offset}" "${driver_common[@]}" >>"${log}" 2>&1; then
      printf '%s\n' running >"${batch_status}"
      ACTIVE_OFFSETS+=("${offset}")
    else
      rc="$?"; printf 'failed-prepare:%s\n' "${rc}" >"${batch_status}"
      printf 'failed-prepare:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
      exit "${rc}"
    fi
  fi
done

# Recheck the entire six-GPU allocation before starting any rank. This avoids
# stranding already-launched workers if a later GPU became occupied meanwhile.
for gpu in "${GPUS[@]}"; do
  assert_gpu_idle "${gpu}" || die "GPU ${gpu} became busy after batch preparation"
done

for offset in "${ACTIVE_OFFSETS[@]}"; do
  for rank in 0 1; do
    gpu="${GPUS[offset * 2 + rank]}"
    seed_label="$(printf 'seed_offset_%02d' "${offset}")"
    output="${OUTPUT_ROOT}/curriculum_s3_512/${seed_label}"
    rank_status="${OUTPUT_ROOT}/status/curriculum_s3_512_${seed_label}_rank${rank}.status"
    rank_log="${OUTPUT_ROOT}/logs/curriculum_s3_512_${seed_label}_rank${rank}.log"
    printf '%s\n' running >"${rank_status}"
    runner_log_message "starting offset${offset}/rank${rank} on GPU ${gpu}"
    (
      rc=0
      CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${DRIVER}" \
        --action generate --output "${output}" --seed-offset "${offset}" \
        --rank "${rank}" "${driver_common[@]}" >>"${rank_log}" 2>&1 || rc="$?"
      if (( rc == 0 )); then printf '%s\n' complete >"${rank_status}"
      else printf 'failed:%s\n' "${rc}" >"${rank_status}"; fi
      exit "${rc}"
    ) &
    PIDS+=("$!"); PID_LABELS+=("offset${offset}/rank${rank}")
  done
done

failed=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[i]}"; then runner_log_message "${PID_LABELS[i]} completed"
  else rc="$?"; failed=1; runner_log_message "${PID_LABELS[i]} failed:${rc}"; fi
done
if (( failed )); then
  printf '%s\n' failed-ranks >"${OUTPUT_ROOT}/status/overall.status"
  exit 1
fi

for offset in "${ACTIVE_OFFSETS[@]}"; do
  seed_label="$(printf 'seed_offset_%02d' "${offset}")"
  output="${OUTPUT_ROOT}/curriculum_s3_512/${seed_label}"
  batch_status="${OUTPUT_ROOT}/status/curriculum_s3_512_${seed_label}.status"
  verify_status="${OUTPUT_ROOT}/status/curriculum_s3_512_${seed_label}_verify.status"
  log="${OUTPUT_ROOT}/logs/curriculum_s3_512_${seed_label}.log"
  printf '%s\n' running >"${verify_status}"
  if verify_batch "${output}" "${offset}" >>"${log}" 2>&1; then
    printf '%s\n' complete >"${verify_status}"
    printf '%s\n' complete >"${batch_status}"
  else
    rc="$?"; printf 'failed:%s\n' "${rc}" >"${verify_status}"
    printf 'failed-verify:%s\n' "${rc}" >"${batch_status}"
    printf 'failed-verify:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
    exit "${rc}"
  fi
done

builder_status="${OUTPUT_ROOT}/status/builder.status"
printf '%s\n' running >"${builder_status}"
if "${PYTHON}" "${BUILDER}" --output "${OUTPUT_ROOT}" \
    >>"${OUTPUT_ROOT}/logs/builder.log" 2>&1; then
  printf '%s\n' complete >"${builder_status}"
  printf '%s\n' complete >"${OUTPUT_ROOT}/status/overall.status"
  runner_log_message "runner completed"
else
  rc="$?"; printf 'failed:%s\n' "${rc}" >"${builder_status}"
  printf 'failed-builder:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
  exit "${rc}"
fi
