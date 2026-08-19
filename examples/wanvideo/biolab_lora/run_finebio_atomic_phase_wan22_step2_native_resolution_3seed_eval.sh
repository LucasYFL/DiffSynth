#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/workspace/yifu/code/DiffSynth}"
PYTHON="${PYTHON:-${REPO}/.venv-biolab-wan/bin/python}"
DRIVER="${DRIVER:-${REPO}/examples/wanvideo/biolab_lora/generate_finebio_atomic_phase_wan22_base.py}"
BUILDER="${BUILDER:-${REPO}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_step2_native_resolution_comparison.py}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730}"
TRAIN_ROOT="${TRAIN_ROOT:-${REPO}/models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z}"
HIGH_LORA="${HIGH_LORA:-${TRAIN_ROOT}/high_noise/step-816.safetensors}"
LOW_LORA="${LOW_LORA:-${TRAIN_ROOT}/low_noise/step-816.safetensors}"
read -r -a GPUS <<<"${WAN_EVAL_GPUS:-0 1 2 3 4 5}"
VRAM_LIMIT="${WAN_VRAM_LIMIT_GB:-80}"
MAX_INITIAL_GPU_MEMORY_MIB="${WAN_MAX_INITIAL_GPU_MEMORY_MIB:-2048}"
OFFSETS=(0 1 2)
RANKS=(0 1 0 1 0 1)
ROW_OFFSETS=(0 0 1 1 2 2)
GPU_SLOTS=(0 1 2 3 4 5)

die() { printf '%s\n' "$*" >&2; exit 2; }
[[ "${#GPUS[@]}" -eq 6 ]] || die "WAN_EVAL_GPUS must contain exactly six GPU indices"
[[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)" -eq 6 ]] ||
  die "WAN_EVAL_GPUS must contain six unique GPU indices"
for command_name in nvidia-smi ffmpeg ffprobe sha256sum flock; do
  command -v "${command_name}" >/dev/null 2>&1 ||
    die "Missing required command: ${command_name}"
done
for path in "${PYTHON}" "${DRIVER}" "${BUILDER}" "${HIGH_LORA}" "${LOW_LORA}"; do
  [[ -f "${path}" ]] || die "Missing required file: ${path}"
done
[[ -x "${PYTHON}" ]] || die "Python is not executable: ${PYTHON}"

assert_gpu_idle() {
  local used_mib
  used_mib="$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)"
  (( used_mib <= MAX_INITIAL_GPU_MEMORY_MIB )) ||
    { printf 'GPU %s is using %s MiB; refusing to launch\n' "$1" "${used_mib}" >&2; return 1; }
}
for gpu in "${GPUS[@]}"; do assert_gpu_idle "${gpu}" || die "Initial GPU idle check failed"; done

if [[ -e "${OUTPUT_ROOT}" ]]; then
  [[ -d "${OUTPUT_ROOT}" ]] || die "Output root is not a directory: ${OUTPUT_ROOT}"
  unexpected="$(
    find "${OUTPUT_ROOT}" -mindepth 1 -maxdepth 1 \
      ! -name logs ! -name status ! -name launch_matrix.tsv \
      ! -name checkpoint_sha256.tsv ! -name index.html \
      ! -name review_manifest.json ! -name report_verification.json \
      ! -name step2_832 -print -quit
  )"
  [[ -z "${unexpected}" ]] ||
    die "Refusing output root with unexpected content: ${unexpected}"
fi
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/status"
exec 9>"${OUTPUT_ROOT}/status/launcher.lock"
flock -n 9 || die "Another launcher holds ${OUTPUT_ROOT}/status/launcher.lock"

export DIFFSYNTH_MODEL_BASE_PATH="${REPO}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPECTED_HIGH_SHA256=c14abf0177998db1dc1903483724c2c9687873bfa9ad1dae6d25c964803c5d86
EXPECTED_LOW_SHA256=866984a6379845797036dc2d52e1124035cfacc18a021a865dc92efd57a00a1f
HIGH_SHA256="$(sha256sum "${HIGH_LORA}" | awk '{print $1}')"
LOW_SHA256="$(sha256sum "${LOW_LORA}" | awk '{print $1}')"
[[ "${HIGH_SHA256}" == "${EXPECTED_HIGH_SHA256}" ]] ||
  die "High-noise checkpoint SHA-256 mismatch: ${HIGH_SHA256}"
[[ "${LOW_SHA256}" == "${EXPECTED_LOW_SHA256}" ]] ||
  die "Low-noise checkpoint SHA-256 mismatch: ${LOW_SHA256}"
{
  printf 'sha256\tpath\n'
  printf '%s\t%s\n' "${HIGH_SHA256}" "${HIGH_LORA}"
  printf '%s\t%s\n' "${LOW_SHA256}" "${LOW_LORA}"
} >"${OUTPUT_ROOT}/checkpoint_sha256.tsv"

{
  printf 'variant\tseed_offset\trank\tworld_size\tgpu\twidth\theight\tconditioning_policy\ttile_size\ttile_stride\tframewise_decoding\tsteps\tcfg\tboundary\tsigma_shift\tquality\thigh_lora\tlow_lora\toutput\n'
  for row in "${!RANKS[@]}"; do
    offset="${ROW_OFFSETS[row]}"
    printf 'step2_832\t%s\t%s\t2\t%s\t832\t480\tfit-black\t30,52\t15,26\tfalse\t40\t3.5\t0.9\t5\t9\t%s\t%s\t%s/step2_832/seed_offset_%02d\n' \
      "${offset}" "${RANKS[row]}" "${GPUS[${GPU_SLOTS[row]}]}" \
      "${HIGH_LORA}" "${LOW_LORA}" "${OUTPUT_ROOT}" "${offset}"
  done
} >"${OUTPUT_ROOT}/launch_matrix.tsv"

driver_common=(
  --width 832 --height 480 --world-size 2 --vram-limit "${VRAM_LIMIT}"
  --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9
  --sigma-shift 5 --quality 9 --conditioning-policy fit-black
  --tile-size 30,52 --tile-stride 15,26
  --lora-high-path "${HIGH_LORA}" --lora-low-path "${LOW_LORA}" --lora-alpha 1.0
)

validate_config() {
  local output="$1" offset="$2"
  "${PYTHON}" - "${output}/generation_config.json" "${offset}" \
    "${HIGH_LORA}" "${LOW_LORA}" <<'PY' || return 1
import json, sys
from pathlib import Path
p, offset, high, low = Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]
try:
    c = json.loads(p.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as e:
    print(f"{p}: invalid generation config: {e}", file=sys.stderr); raise SystemExit(1)
expected = {"width": 832, "height": 480, "save_fps": 16.0, "cfg_scale": 3.5,
 "switch_dit_boundary": 0.9, "num_inference_steps": 40, "sigma_shift": 5.0,
 "quality": 9, "conditioning_image_policy": "fit-black", "tile_size": [30, 52],
 "tile_stride": [15, 26], "framewise_decoding": False}
g = c.get("generation")
bad = {k: (g.get(k) if isinstance(g, dict) else None, v)
       for k, v in expected.items() if not isinstance(g, dict) or g.get(k) != v}
if bad:
    print(f"{p}: generation mismatch: {bad}", file=sys.stderr); raise SystemExit(1)
s = c.get("seed_protocol")
if not isinstance(s, dict) or s.get("offset") != offset:
    print(f"{p}: seed offset mismatch", file=sys.stderr); raise SystemExit(1)
lora = {"high_noise": str(Path(high).expanduser().resolve()),
        "low_noise": str(Path(low).expanduser().resolve()), "alpha": 1.0}
if c.get("lora") != lora:
    print(f"{p}: LoRA mismatch", file=sys.stderr); raise SystemExit(1)
PY
}

verify_batch() {
  local output="$1" offset="$2"
  validate_config "${output}" "${offset}" || return 1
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

runner_log_message() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" >>"${runner_log}"
}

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
  output="${OUTPUT_ROOT}/step2_832/$(printf 'seed_offset_%02d' "${offset}")"
  batch_status="${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${offset}").status"
  log="${OUTPUT_ROOT}/logs/step2_832_$(printf 'seed_offset_%02d' "${offset}").log"
  if batch_is_complete "${output}" "${offset}" >>"${log}" 2>&1; then
    printf '%s\n' complete >"${batch_status}"
  elif [[ -e "${output}" ]]; then
    printf '%s\n' refused-incomplete >"${batch_status}"
    printf '%s\n' refused-incomplete >"${OUTPUT_ROOT}/status/overall.status"
    runner_log_message "refused incomplete pre-existing batch directory: ${output}"
    exit 2
  else
    printf '%s\n' preparing >"${batch_status}"
    if "${PYTHON}" "${DRIVER}" --action prepare --output "${output}" \
        --seed-offset "${offset}" "${driver_common[@]}" >>"${log}" 2>&1; then
      printf '%s\n' running >"${batch_status}"
      ACTIVE_OFFSETS+=("${offset}")
    else
      rc="$?"; printf 'failed-prepare:%s\n' "${rc}" >"${batch_status}"
      printf 'failed-prepare:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
      runner_log_message "offset${offset} prepare failed:${rc}"
      exit "${rc}"
    fi
  fi
done

for offset in "${ACTIVE_OFFSETS[@]}"; do
  for rank in 0 1; do
    slot=$((offset * 2 + rank)); gpu="${GPUS[slot]}"
    output="${OUTPUT_ROOT}/step2_832/$(printf 'seed_offset_%02d' "${offset}")"
    rank_status="${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${offset}")_rank${rank}.status"
    rank_log="${OUTPUT_ROOT}/logs/step2_832_$(printf 'seed_offset_%02d' "${offset}")_rank${rank}.log"
    if ! assert_gpu_idle "${gpu}" >>"${runner_log}" 2>&1; then
      printf '%s\n' refused-gpu-busy >"${rank_status}"
      printf '%s\n' failed-gpu-idle-check >"${OUTPUT_ROOT}/status/overall.status"
      runner_log_message "offset${offset}/rank${rank} GPU ${gpu} idle recheck failed"
      for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null || true; done
      wait "${PIDS[@]:-}" 2>/dev/null || true
      for label in "${PID_LABELS[@]:-}"; do
        prior_offset="${label#offset}"; prior_offset="${prior_offset%%/*}"
        prior_rank="${label##*rank}"
        printf '%s\n' interrupted-gpu-idle-check \
          >"${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${prior_offset}")_rank${prior_rank}.status"
      done
      exit 2
    fi
    printf '%s\n' running >"${rank_status}"
    runner_log_message "starting offset${offset}/rank${rank} on GPU ${gpu}"
    (
      rc=0
      CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${DRIVER}" \
        --action generate --output "${output}" --seed-offset "${offset}" \
        --rank "${rank}" "${driver_common[@]}" >>"${rank_log}" 2>&1 || rc="$?"
      if [[ "${rc}" -eq 0 ]]; then printf '%s\n' complete >"${rank_status}"
      else
        printf 'failed:%s\n' "${rc}" >"${rank_status}"
        printf 'failed-rank%s:%s\n' "${rank}" "${rc}" \
          >"${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${offset}").status"
      fi
      exit "${rc}"
    ) &
    PIDS+=("$!"); PID_LABELS+=("offset${offset}/rank${rank}")
  done
done

failed=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[i]}"; then
    runner_log_message "${PID_LABELS[i]} completed"
  else
    rc="$?"; failed=1
    runner_log_message "${PID_LABELS[i]} failed:${rc}"
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  printf '%s\n' failed-ranks >"${OUTPUT_ROOT}/status/overall.status"
  runner_log_message "runner failed: rank generation"
  exit 1
fi

for offset in "${ACTIVE_OFFSETS[@]}"; do
  output="${OUTPUT_ROOT}/step2_832/$(printf 'seed_offset_%02d' "${offset}")"
  batch_status="${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${offset}").status"
  verify_status="${OUTPUT_ROOT}/status/step2_832_$(printf 'seed_offset_%02d' "${offset}")_verify.status"
  log="${OUTPUT_ROOT}/logs/step2_832_$(printf 'seed_offset_%02d' "${offset}").log"
  printf '%s\n' running >"${verify_status}"
  if verify_batch "${output}" "${offset}" >>"${log}" 2>&1; then
    printf '%s\n' complete >"${verify_status}"
    printf '%s\n' complete >"${batch_status}"
  else
    rc="$?"; printf 'failed:%s\n' "${rc}" >"${verify_status}"
    printf 'failed-verify:%s\n' "${rc}" >"${batch_status}"
    printf 'failed-verify:%s\n' "${rc}" >"${OUTPUT_ROOT}/status/overall.status"
    runner_log_message "offset${offset} verification failed:${rc}"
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
  runner_log_message "builder failed:${rc}"
  exit "${rc}"
fi
