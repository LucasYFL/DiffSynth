#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_export_runpod_cuda_default

WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/biolab_wan_lora_runpod_smoke_1gpu}"
OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_${WAN_NOISE_STAGE}_noise_lora_smoke_1gpu_r64_480x832_mem}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-1}"
MONITOR_GPU="${MONITOR_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}"

(
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"   WAN_NOISE_STAGE="${WAN_NOISE_STAGE}"   DATASET_ROOT="${DATASET_ROOT}"   OUTPUT_PATH="${OUTPUT_PATH}"   NUM_EPOCHS="${NUM_EPOCHS:-1}"   DATASET_REPEAT="${DATASET_REPEAT:-1}"   HEIGHT="${HEIGHT:-480}"   WIDTH="${WIDTH:-832}"   NUM_FRAMES="${NUM_FRAMES:-49}"   LORA_RANK="${LORA_RANK:-64}"   LORA_ALPHA="${LORA_ALPHA:-}"   LORA_DROPOUT="${LORA_DROPOUT:-0.0}"   LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"   GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"   DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"   SAVE_STEPS="${SAVE_STEPS:-1000000}"   EXTRA_INPUTS="${EXTRA_INPUTS:-input_image}"   PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"   bash examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh
) &
train_pid=$!

peak_mem=0
while kill -0 "${train_pid}" 2>/dev/null; do
  mem_used="$(nvidia-smi --id="${MONITOR_GPU}" --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print $1}')"
  gpu_util="$(nvidia-smi --id="${MONITOR_GPU}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print $1}')"
  timestamp="$(date '+%H:%M:%S')"
  echo "GPU_SAMPLE ${timestamp} gpu=${MONITOR_GPU} stage=${WAN_NOISE_STAGE} memory_used_mib=${mem_used} utilization_pct=${gpu_util}"
  if [[ "${mem_used}" =~ ^[0-9]+$ ]] && (( mem_used > peak_mem )); then
    peak_mem="${mem_used}"
  fi
  sleep "${MONITOR_INTERVAL}"
done

status=0
wait "${train_pid}" || status=$?
echo "PEAK_GPU_MEM_MIB=${peak_mem}"
exit "${status}"
