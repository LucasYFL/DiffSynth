#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_export_runpod_cuda_default
biolab_activate_env

FRAME_SWEEP="${FRAME_SWEEP:-81,121,161}"
RANK_SWEEP="${RANK_SWEEP:-64,128}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
OUTPUT_FPS="${OUTPUT_FPS:-8}"
SMOKE_CLIPS="${SMOKE_CLIPS:-1}"
SMOKE_SOURCES="${SMOKE_SOURCES:-finebio,lsv}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
SWEEP_NAME="${SWEEP_NAME:-$(date +%Y%m%d_%H%M%S)}"
SWEEP_DATA_ROOT="${SWEEP_DATA_ROOT:-${REPO_ROOT}/data/biolab_wan_lora_frame_sweep_${SWEEP_NAME}}"
SWEEP_OUTPUT_ROOT="${SWEEP_OUTPUT_ROOT:-${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_frame_sweep_${SWEEP_NAME}}"
SUMMARY_PATH="${SUMMARY_PATH:-${SWEEP_OUTPUT_ROOT}/summary.tsv}"
PREPARE_DATASETS="${PREPARE_DATASETS:-1}"
MONITOR_GPU="${MONITOR_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}"
GPU_GUARD="${GPU_GUARD:-1}"
MAX_BUSY_GPU_MEM_MIB="${MAX_BUSY_GPU_MEM_MIB:-4096}"
MAX_BUSY_GPU_UTIL_PCT="${MAX_BUSY_GPU_UTIL_PCT:-10}"

if [[ "${GPU_GUARD}" == "1" && "${ALLOW_BUSY_GPU:-0}" != "1" ]]; then
  read -r guard_mem guard_util < <(
    nvidia-smi --id="${MONITOR_GPU}" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits       | awk -F, 'NR==1 {gsub(/ /, "", $1); gsub(/ /, "", $2); print $1, $2}'
  )
  if [[ "${guard_mem}" =~ ^[0-9]+$ && "${guard_util}" =~ ^[0-9]+$ ]]; then
    if (( guard_mem > MAX_BUSY_GPU_MEM_MIB || guard_util > MAX_BUSY_GPU_UTIL_PCT )); then
      echo "GPU ${MONITOR_GPU} appears busy: memory_used_mib=${guard_mem}, utilization_pct=${guard_util}. Set ALLOW_BUSY_GPU=1 to override." >&2
      exit 2
    fi
  fi
fi

mkdir -p "${SWEEP_OUTPUT_ROOT}"
printf "frames\trank\tstage\tstatus\tpeak_gpu_mem_mib\tdataset_root\toutput_path\tlog_path\n" > "${SUMMARY_PATH}"

for frames in ${FRAME_SWEEP//,/ }; do
  min_duration="$(
    "${BIOLAB_PYTHON}" -c 'import sys; print(f"{int(sys.argv[1]) / float(sys.argv[2]):.6f}")' "${frames}" "${OUTPUT_FPS}"
  )"
  dataset_root="${SWEEP_DATA_ROOT}/${frames}f_fullstep"

  if [[ "${PREPARE_DATASETS}" == "1" ]]; then
    "${BIOLAB_PYTHON}" examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py \
      --sources "${SMOKE_SOURCES}" \
      --output-root "${dataset_root}" \
      --max-clips "${SMOKE_CLIPS}" \
      --min-duration "${min_duration}" \
      --window-duration 0 \
      --output-fps "${OUTPUT_FPS}" \
      --target-num-frames "${frames}" \
      --test-fraction 0 \
      --clean-output
  fi

  for rank in ${RANK_SWEEP//,/ }; do
    output_path="${SWEEP_OUTPUT_ROOT}/${WAN_NOISE_STAGE}_r${rank}_${frames}f"
    log_path="${output_path}/smoke.log"
    mkdir -p "${output_path}"
    status=0
    (
      export WAN_NOISE_STAGE
      export DATASET_ROOT="${dataset_root}"
      export OUTPUT_PATH="${output_path}"
      export HEIGHT
      export WIDTH
      export NUM_FRAMES="${frames}"
      export LORA_RANK="${rank}"
      export NUM_EPOCHS="${NUM_EPOCHS:-1}"
      export DATASET_REPEAT="${DATASET_REPEAT:-1}"
      export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
      export DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"
      export SAVE_STEPS="${SAVE_STEPS:-1000000}"
      export MONITOR_INTERVAL="${MONITOR_INTERVAL:-1}"
      bash examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh
    ) 2>&1 | tee "${log_path}" || status=$?

    peak="$(awk -F= '/^PEAK_GPU_MEM_MIB=/ {value=$2} END {print value+0}' "${log_path}")"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "${frames}" "${rank}" "${WAN_NOISE_STAGE}" "${status}" "${peak}" \
      "${dataset_root}" "${output_path}" "${log_path}" >> "${SUMMARY_PATH}"
  done
done

echo "Frame/rank sweep summary: ${SUMMARY_PATH}"
