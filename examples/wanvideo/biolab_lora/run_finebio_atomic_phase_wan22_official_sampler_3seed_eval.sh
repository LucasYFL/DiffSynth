#!/usr/bin/env bash
set -euo pipefail

REPO=/workspace/yifu/code/DiffSynth
PYTHON="${REPO}/.venv-biolab-wan/bin/python"
DRIVER="${REPO}/examples/wanvideo/biolab_lora/generate_finebio_atomic_phase_wan22_base.py"
OUTPUT_ROOT="${REPO}/outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728"
R128_ROOT="${REPO}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5"
R256_ROOT="${REPO}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_512x384_16fps_gbs5"
read -r -a GPUS <<<"${WAN_EVAL_GPUS:-1 3 4 5}"
SEED_OFFSETS=(0 1 2)
VRAM_LIMIT="${WAN_VRAM_LIMIT_GB:-80}"
MAX_INITIAL_GPU_MEMORY_MIB="${WAN_MAX_INITIAL_GPU_MEMORY_MIB:-2048}"

MODEL_LABELS=(base r128_epoch1 r128_epoch2 r256_latest)
HIGH_LORAS=(
  ""
  "${R128_ROOT}/high_noise/step-1170.safetensors"
  "${R128_ROOT}/high_noise/step-2340.safetensors"
  "${R256_ROOT}/high_noise/step-1170.safetensors"
)
LOW_LORAS=(
  ""
  "${R128_ROOT}/low_noise/step-1170.safetensors"
  "${R128_ROOT}/low_noise/step-2340.safetensors"
  "${R256_ROOT}/low_noise/step-1000.safetensors"
)

if [[ "${#GPUS[@]}" -ne "${#MODEL_LABELS[@]}" ]]; then
  printf 'WAN_EVAL_GPUS must contain exactly %s GPU indices\n' "${#MODEL_LABELS[@]}" >&2
  exit 2
fi
unique_gpu_count="$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l)"
if [[ "${unique_gpu_count}" -ne "${#GPUS[@]}" ]]; then
  printf 'WAN_EVAL_GPUS contains duplicate GPU indices: %s\n' "${GPUS[*]}" >&2
  exit 2
fi

for command_name in nvidia-smi ffmpeg ffprobe sha256sum; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    printf 'Missing required command: %s\n' "${command_name}" >&2
    exit 2
  fi
done
if [[ ! -x "${PYTHON}" ]]; then
  printf 'Missing Python environment: %s\n' "${PYTHON}" >&2
  exit 2
fi
if [[ ! -f "${DRIVER}" ]]; then
  printf 'Missing generation driver: %s\n' "${DRIVER}" >&2
  exit 2
fi
for path in "${HIGH_LORAS[@]}" "${LOW_LORAS[@]}"; do
  if [[ -n "${path}" && ! -f "${path}" ]]; then
    printf 'Missing LoRA checkpoint: %s\n' "${path}" >&2
    exit 2
  fi
done

for gpu in "${GPUS[@]}"; do
  used_mib="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits)"
  if (( used_mib > MAX_INITIAL_GPU_MEMORY_MIB )); then
    printf 'GPU %s is already using %s MiB; refusing to launch\n' "${gpu}" "${used_mib}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/status"
if [[ -f "${OUTPUT_ROOT}/status/overall.status" ]] &&
   [[ "$(tr -d '[:space:]' <"${OUTPUT_ROOT}/status/overall.status")" == complete ]]; then
  printf 'Evaluation is already complete: %s\n' "${OUTPUT_ROOT}"
  exit 0
fi

printf '%s\n' "$$" >"${OUTPUT_ROOT}/status/launcher.pid"
printf '%s\n' running >"${OUTPUT_ROOT}/status/overall.status"

export DIFFSYNTH_MODEL_BASE_PATH="${REPO}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CHECKSUMS="${OUTPUT_ROOT}/checkpoint_sha256.tsv"
{
  printf 'sha256\tpath\n'
  for path in "${HIGH_LORAS[@]}" "${LOW_LORAS[@]}"; do
    if [[ -n "${path}" ]]; then
      sha256sum "${path}"
    fi
  done | sort -u | while read -r digest path; do
    printf '%s\t%s\n' "${digest}" "${path}"
  done
} >"${CHECKSUMS}"

MATRIX="${OUTPUT_ROOT}/launch_matrix.tsv"
{
  printf 'variant\tgpu\tseed_offset\tsteps\tcfg\tboundary\tsigma_shift\tquality\thigh_lora\tlow_lora\toutput\n'
  for index in "${!MODEL_LABELS[@]}"; do
    for offset in "${SEED_OFFSETS[@]}"; do
      printf '%s\t%s\t%s\t40\t3.5\t0.9\t5\t9\t%s\t%s\t%s/%s/seed_offset_%02d\n' \
        "${MODEL_LABELS[index]}" "${GPUS[index]}" "${offset}" \
        "${HIGH_LORAS[index]}" "${LOW_LORAS[index]}" \
        "${OUTPUT_ROOT}" "${MODEL_LABELS[index]}" "${offset}"
    done
  done
} >"${MATRIX}"

run_variant() {
  local index="$1"
  local label="${MODEL_LABELS[index]}"
  local gpu="${GPUS[index]}"
  local high_lora="${HIGH_LORAS[index]}"
  local low_lora="${LOW_LORAS[index]}"
  local offset
  local seed_label
  local output
  local seed_log
  local -a lora_args=()

  if [[ -n "${high_lora}" ]]; then
    lora_args=(
      --lora-high-path "${high_lora}"
      --lora-low-path "${low_lora}"
      --lora-alpha 1.0
    )
  fi

  printf '%s\n' running >"${OUTPUT_ROOT}/status/${label}.status"
  for offset in "${SEED_OFFSETS[@]}"; do
    seed_label="$(printf 'seed_offset_%02d' "${offset}")"
    output="${OUTPUT_ROOT}/${label}/${seed_label}"
    seed_log="${OUTPUT_ROOT}/logs/${label}_${seed_label}.log"
    {
      printf '[%s] starting %s %s on physical GPU %s\n' \
        "$(date -u +%FT%TZ)" "${label}" "${seed_label}" "${gpu}"
      "${PYTHON}" "${DRIVER}" --action prepare --output "${output}" \
        --world-size 1 --vram-limit "${VRAM_LIMIT}" \
        --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9 \
        --sigma-shift 5 --quality 9 --seed-offset "${offset}" \
        "${lora_args[@]}"
      CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${DRIVER}" \
        --action generate --output "${output}" \
        --world-size 1 --rank 0 --vram-limit "${VRAM_LIMIT}" \
        --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9 \
        --sigma-shift 5 --quality 9 --seed-offset "${offset}" \
        "${lora_args[@]}"
      "${PYTHON}" "${DRIVER}" --action verify --output "${output}" \
        --vram-limit "${VRAM_LIMIT}" \
        --steps 40 --cfg-scale 3.5 --switch-dit-boundary 0.9 \
        --sigma-shift 5 --quality 9 --seed-offset "${offset}" \
        "${lora_args[@]}"
      printf '[%s] complete %s %s\n' "$(date -u +%FT%TZ)" "${label}" "${seed_label}"
    } >>"${seed_log}" 2>&1
  done
  printf '%s\n' complete >"${OUTPUT_ROOT}/status/${label}.status"
}

PIDS=()
terminate_children() {
  trap - INT TERM
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  printf '%s\n' interrupted >"${OUTPUT_ROOT}/status/overall.status"
  exit 130
}
trap terminate_children INT TERM

{
  printf '[%s] launching official-schedule evaluation on GPUs %s\n' \
    "$(date -u +%FT%TZ)" "${GPUS[*]}"
  printf 'Matrix: %s\n' "${MATRIX}"
  printf 'Checkpoint hashes: %s\n' "${CHECKSUMS}"
} >>"${OUTPUT_ROOT}/logs/runner.log"

for index in "${!MODEL_LABELS[@]}"; do
  run_variant "${index}" &
  pid="$!"
  PIDS+=("${pid}")
  printf '%s\n' "${pid}" >"${OUTPUT_ROOT}/status/${MODEL_LABELS[index]}.pid"
done

set +e
failed=0
for index in "${!PIDS[@]}"; do
  wait "${PIDS[index]}"
  status="$?"
  if [[ "${status}" -ne 0 ]]; then
    printf '[%s] failed %s on GPU %s with status %s\n' \
      "$(date -u +%FT%TZ)" "${MODEL_LABELS[index]}" "${GPUS[index]}" "${status}" \
      >>"${OUTPUT_ROOT}/logs/runner.log"
    printf 'failed:%s\n' "${status}" >"${OUTPUT_ROOT}/status/${MODEL_LABELS[index]}.status"
    failed=1
  fi
done
set -e

if [[ "${failed}" -ne 0 ]]; then
  printf '%s\n' failed >"${OUTPUT_ROOT}/status/overall.status"
  exit 1
fi
printf '%s\n' complete >"${OUTPUT_ROOT}/status/overall.status"
printf '[%s] all model variants complete\n' "$(date -u +%FT%TZ)" \
  >>"${OUTPUT_ROOT}/logs/runner.log"
