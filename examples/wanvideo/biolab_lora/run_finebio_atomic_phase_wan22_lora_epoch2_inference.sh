#!/usr/bin/env bash
set -euo pipefail

REPO=/workspace/yifu/code/DiffSynth
OUTPUT="${REPO}/outputs/finebio_atomic_phase_16fps_wan22_lora_epoch2_512x384"
PYTHON="${REPO}/.venv-biolab-wan/bin/python"
DRIVER="${REPO}/examples/wanvideo/biolab_lora/generate_finebio_atomic_phase_wan22_base.py"
BUILDER="${REPO}/examples/wanvideo/biolab_lora/build_finebio_atomic_phase_wan22_epoch_comparison.py"
HIGH_LORA="${REPO}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/high_noise/step-2340.safetensors"
LOW_LORA="${REPO}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/low_noise/step-2340.safetensors"
read -r -a GPUS <<<"${WAN_GPUS:-0 1 2 3 4 5}"
WORLD_SIZE="${#GPUS[@]}"
if [[ "${WORLD_SIZE}" -eq 0 ]]; then
  printf 'WAN_GPUS must contain at least one GPU index\n' >&2
  exit 2
fi

mkdir -p "${OUTPUT}/logs"
exec >>"${OUTPUT}/logs/runner.log" 2>&1
export DIFFSYNTH_MODEL_BASE_PATH="${REPO}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON}" "${DRIVER}" --action prepare --output "${OUTPUT}" \
  --lora-high-path "${HIGH_LORA}" --lora-low-path "${LOW_LORA}" \
  --lora-alpha 1.0 --world-size "${WORLD_SIZE}" --vram-limit 80

printf '[%s] launching %s Wan LoRA workers on GPUs %s\n' \
  "$(date -u +%FT%TZ)" "${WORLD_SIZE}" "${GPUS[*]}"
PIDS=()
for rank in "${!GPUS[@]}"; do
  gpu="${GPUS[rank]}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${DRIVER}" \
    --action generate --output "${OUTPUT}" \
    --world-size "${WORLD_SIZE}" --rank "${rank}" \
    --lora-high-path "${HIGH_LORA}" --lora-low-path "${LOW_LORA}" \
    --lora-alpha 1.0 --vram-limit 80 \
    >"${OUTPUT}/logs/rank${rank}.log" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${OUTPUT}/logs/rank${rank}.pid"
done

set +e
failed=0
for rank in "${!PIDS[@]}"; do
  wait "${PIDS[rank]}"
  status=$?
  if [[ "${status}" -ne 0 ]]; then
    printf '[%s] worker failure: rank%s gpu%s status=%s\n' \
      "$(date -u +%FT%TZ)" "${rank}" "${GPUS[rank]}" "${status}" >&2
    failed=1
  fi
done
set -e
if [[ "${failed}" -ne 0 ]]; then
  exit 1
fi

"${PYTHON}" "${DRIVER}" --action verify --output "${OUTPUT}" \
  --lora-high-path "${HIGH_LORA}" --lora-low-path "${LOW_LORA}" \
  --lora-alpha 1.0 --vram-limit 80 \
  | tee "${OUTPUT}/logs/verification.log"
cd "${REPO}"
"${PYTHON}" "${BUILDER}" >"${OUTPUT}/logs/html_integration.log" 2>&1
printf '[%s] Wan epoch-2 LoRA inference and four-column HTML complete\n' "$(date -u +%FT%TZ)"
