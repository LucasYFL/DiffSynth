#!/usr/bin/env bash
set -euo pipefail

REPO="/workspace/yifu/code/DiffSynth"
PYTHON="${PYTHON:-${REPO}/.venv-biolab-wan/bin/python}"
DIAGNOSTICS_PYTHON="${DIAGNOSTICS_PYTHON:-python}"
DRIVER="${DRIVER:-${REPO}/examples/wanvideo/biolab_lora/generate_finebio_atomic_phase_wan22_base.py}"
BUILDER="${BUILDER:-${REPO}/examples/wanvideo/biolab_full/build_finebio_atomic_phase_wan22_full_s3_native_resolution_comparison.py}"
STORYBOARD_BUILDER="${STORYBOARD_BUILDER:-${REPO}/examples/wanvideo/biolab_full/build_finebio_atomic_phase_wan22_full_s3_visual_audit_storyboards.py}"
DIAGNOSTICS="${DIAGNOSTICS:-${REPO}/examples/wanvideo/biolab_lora/analyze_finebio_atomic_phase_wan22_temporal_diagnostics.py}"
RECOVERY_DRIVER="${RECOVERY_DRIVER:-${REPO}/examples/wanvideo/biolab_full/regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py}"
EVAL_DATA_ROOT="${EVAL_DATA_ROOT:-/workspace/yifu/data/finebio_atomic_phase_ltx23_frozen_eval_20_16fps_512x384_v1}"
SOURCE_MANIFEST="${EVAL_DATA_ROOT}/manifest.json"
SOURCE_VERIFICATION="${EVAL_DATA_ROOT}/verification.json"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/outputs/finebio_atomic_phase_wan22_full_s3_vs_lora_curriculum_s3_native_eval_20260807}"
FULL_ROOT="${REPO}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_full_zero2_bf16_6gpu_seed17_length_curriculum_v1"
HIGH_STAGE_DIR="${FULL_ROOT}/high_noise/stage3_le337f"
LOW_STAGE_DIR="${FULL_ROOT}/low_noise/stage3_le337f"
HIGH_FULL="${HIGH_STAGE_DIR}/final.safetensors"
LOW_FULL="${LOW_STAGE_DIR}/final.safetensors"
EXPECTED_HIGH_SHA="42d9259b5fe352f43cdacadf67aeb23f9393dd2da2e96d7f5e24cc434142ee11"
EXPECTED_LOW_SHA="be4e5df8c9c2130ad6e9052246a09d8fd9acc66e437809e4e537d67048b95137"
EXPECTED_MODEL_HASH="5b013604280dd715f8457c6ed6d6a626"
OFFSETS=(0 1 2)
VRAM_LIMIT="${WAN_VRAM_LIMIT_GB:-80}"
MAX_INITIAL_GPU_MEMORY_MIB="${WAN_MAX_INITIAL_GPU_MEMORY_MIB:-2048}"
PREFLIGHT_ONLY=0

die() { printf '%s\n' "$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
Usage: run_finebio_atomic_phase_wan22_full_s3_native_resolution_3seed_eval.sh [--preflight-only]

Without arguments, generate 20 frozen FineBio conditions at three matched seed
offsets from the paired full-weight S3 checkpoints, verify all 60 new videos,
build the six-arm native report, render 60 lossless temporal storyboards, and
run the same temporal diagnostics used by the previous LoRA curriculum audit.
--preflight-only validates all immutable inputs and GPU availability without
creating the output root or loading a model.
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

for command_name in nvidia-smi ffmpeg ffprobe sha256sum flock awk find df; do
  command -v "${command_name}" >/dev/null 2>&1 ||
    die "Missing required command: ${command_name}"
done
for path in "${PYTHON}" "${DRIVER}" "${BUILDER}" "${STORYBOARD_BUILDER}" \
    "${DIAGNOSTICS}" "${RECOVERY_DRIVER}" "${SOURCE_MANIFEST}" \
    "${SOURCE_VERIFICATION}" "${HIGH_FULL}" "${LOW_FULL}"; do
  [[ -f "${path}" ]] || die "Missing required file: ${path}"
done
[[ -x "${PYTHON}" ]] || die "Python is not executable: ${PYTHON}"
command -v "${DIAGNOSTICS_PYTHON}" >/dev/null 2>&1 ||
  die "Diagnostics Python is not executable: ${DIAGNOSTICS_PYTHON}"

# Independently replay and verify the recovered frozen media before any GPU work.
"${PYTHON}" "${RECOVERY_DRIVER}" --action verify --output "${EVAL_DATA_ROOT}" >/dev/null

# Validate all six curriculum lineage markers, S2->S3 warm starts, full-training
# arguments, final symlinks, exact SHAs, and prior comparison artifact hashes.
"${PYTHON}" "${BUILDER}" --preflight >/dev/null

HIGH_RESOLVED="$(readlink -f "${HIGH_FULL}")"
LOW_RESOLVED="$(readlink -f "${LOW_FULL}")"
[[ -n "${HIGH_RESOLVED}" && -n "${LOW_RESOLVED}" ]] ||
  die "Cannot resolve final full checkpoints"
HIGH_SHA="$(sha256sum "${HIGH_RESOLVED}" | awk '{print $1}')"
LOW_SHA="$(sha256sum "${LOW_RESOLVED}" | awk '{print $1}')"
[[ "${HIGH_SHA}" == "${EXPECTED_HIGH_SHA}" ]] || die "High checkpoint SHA mismatch"
[[ "${LOW_SHA}" == "${EXPECTED_LOW_SHA}" ]] || die "Low checkpoint SHA mismatch"

"${PYTHON}" - "${HIGH_RESOLVED}" "${LOW_RESOLVED}" "${EXPECTED_MODEL_HASH}" <<'PY'
import sys
from diffsynth.configs import MODEL_CONFIGS
from diffsynth.core.loader import hash_model_file

high, low, expected = sys.argv[1:]
for label, path in (("high", high), ("low", low)):
    actual = hash_model_file(path)
    if actual != expected:
        raise SystemExit(f"{label} architecture hash {actual} != {expected}")
    matches = [
        config for config in MODEL_CONFIGS
        if config["model_hash"] == actual
        and config["model_name"] == "wan_video_dit"
    ]
    if len(matches) != 1 or matches[0]["extra_kwargs"].get("in_dim") != 36:
        raise SystemExit(f"{label} checkpoint does not uniquely resolve to I2V A14B")
PY

assert_gpu_idle() {
  local gpu="$1" used_mib
  used_mib="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits)"
  (( used_mib <= MAX_INITIAL_GPU_MEMORY_MIB )) || {
    printf 'GPU %s is using %s MiB; refusing to launch\n' "${gpu}" "${used_mib}" >&2
    return 1
  }
}
for gpu in 0 1 2 3 4 5; do
  assert_gpu_idle "${gpu}" || die "Initial GPU idle check failed"
done

AVAILABLE_KIB="$(df -Pk "${REPO}/outputs" | awk 'NR==2 {print $4}')"
(( AVAILABLE_KIB >= 5 * 1024 * 1024 )) ||
  die "Less than 5 GiB is available for videos, storyboards, and diagnostics"

if (( PREFLIGHT_ONLY )); then
  printf 'Preflight passed; no output directory was created and no inference was launched.\n'
  printf 'High full SHA256: %s\n' "${HIGH_SHA}"
  printf 'Low full SHA256:  %s\n' "${LOW_SHA}"
  printf 'Checkpoint architecture hash: %s\n' "${EXPECTED_MODEL_HASH}"
  exit 0
fi

if [[ -e "${OUTPUT_ROOT}" ]]; then
  [[ -d "${OUTPUT_ROOT}" ]] || die "Output root is not a directory: ${OUTPUT_ROOT}"
  if [[ -f "${OUTPUT_ROOT}/status/overall.status" ]] &&
      [[ "$(tr -d '[:space:]' <"${OUTPUT_ROOT}/status/overall.status")" == complete ]]; then
    printf 'Verified run is already complete: %s\n' "${OUTPUT_ROOT}"
    exit 0
  fi
  die "Refusing pre-existing incomplete output root: ${OUTPUT_ROOT}"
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
  printf '%s\t%s\n' "${HIGH_SHA}" "${HIGH_RESOLVED}"
  printf '%s\t%s\n' "${LOW_SHA}" "${LOW_RESOLVED}"
} >"${OUTPUT_ROOT}/checkpoint_sha256.tsv"

{
  printf 'variant\tseed_offset\trank\tworld_size\tgpu\twidth\theight\tconditioning_policy\ttile_size\ttile_stride\tframewise_decoding\tsteps\tcfg\tboundary\tsigma_shift\tquality\thigh_full\tlow_full\toutput\n'
  for offset in "${OFFSETS[@]}"; do
    for rank in 0 1; do
      gpu="$((offset * 2 + rank))"
      printf 'full_s3_512\t%s\t%s\t2\t%s\t512\t384\tstretch\t30,52\t15,26\tfalse\t40\t3.5\t0.9\t5\t9\t%s\t%s\t%s/full_s3_512/seed_offset_%02d\n' \
        "${offset}" "${rank}" "${gpu}" "${HIGH_RESOLVED}" "${LOW_RESOLVED}" \
        "${OUTPUT_ROOT}" "${offset}"
    done
  done
} >"${OUTPUT_ROOT}/launch_matrix.tsv"

driver_common=(
  --width 512 --height 384 --world-size 2 --vram-limit "${VRAM_LIMIT}"
  --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9
  --sigma-shift 5 --quality 9 --conditioning-policy stretch
  --tile-size 30,52 --tile-stride 15,26
  --source-manifest "${SOURCE_MANIFEST}"
  --source-verification "${SOURCE_VERIFICATION}"
  --full-high-path "${HIGH_RESOLVED}" --full-low-path "${LOW_RESOLVED}"
)

validate_config() {
  local output="$1" offset="$2"
  "${PYTHON}" - "${output}/generation_config.json" "${offset}" \
      "${HIGH_RESOLVED}" "${LOW_RESOLVED}" "${SOURCE_MANIFEST}" \
      "${SOURCE_VERIFICATION}" <<'PY'
import json, sys
from pathlib import Path

path, offset, high, low, source_manifest, source_verification = (
    Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]
)
config = json.loads(path.read_text(encoding="utf-8"))
expected_generation = {
    "width": 512, "height": 384, "save_fps": 16.0,
    "cfg_scale": 3.5, "switch_dit_boundary": 0.9,
    "num_inference_steps": 40, "sigma_shift": 5.0, "quality": 9,
    "conditioning_image_policy": "stretch", "tile_size": [30, 52],
    "tile_stride": [15, 26], "framewise_decoding": False,
}
generation = config.get("generation")
bad = {
    key: (generation.get(key) if isinstance(generation, dict) else None, value)
    for key, value in expected_generation.items()
    if not isinstance(generation, dict) or generation.get(key) != value
}
if bad:
    raise SystemExit(f"{path}: generation mismatch: {bad}")
if config.get("seed_protocol", {}).get("offset") != offset:
    raise SystemExit(f"{path}: seed offset mismatch")
if config.get("lora") is not None:
    raise SystemExit(f"{path}: LoRA must be null for full-weight inference")
expected_full = {
    "high_noise": str(Path(high).resolve()),
    "low_noise": str(Path(low).resolve()),
}
if config.get("full_weight") != expected_full:
    raise SystemExit(f"{path}: full checkpoint pair mismatch")
if config.get("source_manifest") != str(Path(source_manifest).resolve()):
    raise SystemExit(f"{path}: recovered source manifest mismatch")
if config.get("source_verification") != str(Path(source_verification).resolve()):
    raise SystemExit(f"{path}: recovered source verification mismatch")
PY
}

verify_batch() {
  local output="$1" offset="$2"
  validate_config "${output}" "${offset}"
  "${PYTHON}" "${DRIVER}" --action verify --output "${output}" \
    --seed-offset "${offset}" "${driver_common[@]}"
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
runner_log_message "runner started with paired full-weight S3 checkpoints"

for offset in "${OFFSETS[@]}"; do
  seed_label="$(printf 'seed_offset_%02d' "${offset}")"
  output="${OUTPUT_ROOT}/full_s3_512/${seed_label}"
  batch_status="${OUTPUT_ROOT}/status/full_s3_512_${seed_label}.status"
  log="${OUTPUT_ROOT}/logs/full_s3_512_${seed_label}.log"
  if [[ -e "${output}" ]]; then
    printf '%s\n' refused-incomplete >"${batch_status}"
    printf '%s\n' refused-incomplete >"${OUTPUT_ROOT}/status/overall.status"
    die "Refusing pre-existing batch without a completed-root contract: ${output}"
  fi
  printf '%s\n' preparing >"${batch_status}"
  if "${PYTHON}" "${DRIVER}" --action prepare --output "${output}" \
      --seed-offset "${offset}" "${driver_common[@]}" >>"${log}" 2>&1; then
    validate_config "${output}" "${offset}" >>"${log}" 2>&1
    printf '%s\n' running >"${batch_status}"
    ACTIVE_OFFSETS+=("${offset}")
  else
    rc="$?"
    printf 'failed-prepare:%s\n' "${rc}" >"${batch_status}"
    printf 'failed-prepare:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
    exit "${rc}"
  fi
done

for gpu in 0 1 2 3 4 5; do
  assert_gpu_idle "${gpu}" || die "GPU ${gpu} became busy after preparation"
done

for offset in "${ACTIVE_OFFSETS[@]}"; do
  for rank in 0 1; do
    gpu="$((offset * 2 + rank))"
    seed_label="$(printf 'seed_offset_%02d' "${offset}")"
    output="${OUTPUT_ROOT}/full_s3_512/${seed_label}"
    rank_status="${OUTPUT_ROOT}/status/full_s3_512_${seed_label}_rank${rank}.status"
    rank_log="${OUTPUT_ROOT}/logs/full_s3_512_${seed_label}_rank${rank}.log"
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
    PIDS+=("$!")
    PID_LABELS+=("offset${offset}/rank${rank}")
  done
done

failed=0
for index in "${!PIDS[@]}"; do
  if wait "${PIDS[index]}"; then
    runner_log_message "${PID_LABELS[index]} completed"
  else
    rc="$?"
    failed=1
    runner_log_message "${PID_LABELS[index]} failed:${rc}"
  fi
done
if (( failed )); then
  printf '%s\n' failed-ranks >"${OUTPUT_ROOT}/status/overall.status"
  exit 1
fi

for offset in "${ACTIVE_OFFSETS[@]}"; do
  seed_label="$(printf 'seed_offset_%02d' "${offset}")"
  output="${OUTPUT_ROOT}/full_s3_512/${seed_label}"
  batch_status="${OUTPUT_ROOT}/status/full_s3_512_${seed_label}.status"
  verify_status="${OUTPUT_ROOT}/status/full_s3_512_${seed_label}_verify.status"
  log="${OUTPUT_ROOT}/logs/full_s3_512_${seed_label}.log"
  printf '%s\n' running >"${verify_status}"
  if verify_batch "${output}" "${offset}" >>"${log}" 2>&1; then
    printf '%s\n' complete >"${verify_status}"
    printf '%s\n' complete >"${batch_status}"
  else
    rc="$?"
    printf 'failed:%s\n' "${rc}" >"${verify_status}"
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
else
  rc="$?"
  printf 'failed:%s\n' "${rc}" >"${builder_status}"
  printf 'failed-builder:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
  exit "${rc}"
fi

storyboard_status="${OUTPUT_ROOT}/status/storyboards.status"
printf '%s\n' running >"${storyboard_status}"
if "${PYTHON}" "${STORYBOARD_BUILDER}" "${OUTPUT_ROOT}/review_manifest.json" \
    --workers 4 >>"${OUTPUT_ROOT}/logs/storyboards.log" 2>&1; then
  printf '%s\n' complete >"${storyboard_status}"
else
  rc="$?"
  printf 'failed:%s\n' "${rc}" >"${storyboard_status}"
  printf 'failed-storyboards:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
  exit "${rc}"
fi

diagnostics_status="${OUTPUT_ROOT}/status/temporal_diagnostics.status"
printf '%s\n' running >"${diagnostics_status}"
if "${DIAGNOSTICS_PYTHON}" "${DIAGNOSTICS}" \
    --review-manifest "${OUTPUT_ROOT}/review_manifest.json" \
    --output-dir "${OUTPUT_ROOT}/temporal_diagnostics" \
    --workers 8 --require-variant-count 6 \
    >>"${OUTPUT_ROOT}/logs/temporal_diagnostics.log" 2>&1; then
  printf '%s\n' complete >"${diagnostics_status}"
else
  rc="$?"
  printf 'failed:%s\n' "${rc}" >"${diagnostics_status}"
  printf 'failed-diagnostics:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
  exit "${rc}"
fi

printf '%s\n' complete >"${OUTPUT_ROOT}/status/overall.status"
runner_log_message "runner completed: inference, native report, storyboards, diagnostics"
