#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_activate_env

SWEEP_OUTPUT_ROOT="${SWEEP_OUTPUT_ROOT:-${REPO_ROOT}/models/train/biolab_wan22_ti2v_5b_lora_sweep_1gpu}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/biolab_wan_lora_split_smoke}"

if [[ -n "${SWEEP_CONFIGS:-}" ]]; then
  mapfile -t configs <<< "${SWEEP_CONFIGS}"
else
  configs=(
    "r16_attn_mlp|16|q,k,v,o,ffn.0,ffn.2"
    "r32_attn_mlp|32|q,k,v,o,ffn.0,ffn.2"
    "r64_attn_mlp|64|q,k,v,o,ffn.0,ffn.2"
    "r32_attn_only|32|q,k,v,o"
  )
fi

mkdir -p "${SWEEP_OUTPUT_ROOT}"
summary_path="${SWEEP_OUTPUT_ROOT}/summary.tsv"
printf "label\trank\talpha\tdropout\ttargets\tpeak_gpu_mem_mib\tcheckpoint_bytes\tstatus\n" > "${summary_path}"

for spec in "${configs[@]}"; do
  [[ -z "${spec}" ]] && continue
  IFS='|' read -r label rank targets alpha dropout <<< "${spec}"
  if [[ -z "${label}" || -z "${rank}" || -z "${targets}" ]]; then
    echo "Bad sweep spec: ${spec}" >&2
    exit 1
  fi
  alpha="${alpha:-}"
  dropout="${dropout:-0.0}"

  output_path="${SWEEP_OUTPUT_ROOT}/${label}"
  log_path="${output_path}/smoke.log"
  mkdir -p "${output_path}"
  echo "Running ${label}: rank=${rank}, alpha=${alpha:-rank}, dropout=${dropout}, targets=${targets}"

  status=0
  LORA_RANK="${rank}" \
  LORA_ALPHA="${alpha}" \
  LORA_DROPOUT="${dropout}" \
  LORA_TARGET_MODULES="${targets}" \
  DATASET_ROOT="${DATASET_ROOT}" \
  OUTPUT_PATH="${output_path}" \
  bash examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh 2>&1 | tee "${log_path}" || status=$?

  peak_mem="$(awk -F= '/^PEAK_GPU_MEM_MIB=/ {print $2}' "${log_path}" | tail -1)"
  ckpt_path="$(find "${output_path}" -maxdepth 1 -type f -name '*.safetensors' | sort | tail -1)"
  ckpt_bytes=0
  if [[ -n "${ckpt_path}" ]]; then
    ckpt_bytes="$(stat -c '%s' "${ckpt_path}")"
    PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}" "${BIOLAB_PYTHON}" \
      examples/wanvideo/biolab_lora/summarize_lora_checkpoint.py "${ckpt_path}" > "${output_path}/checkpoint_summary.txt"
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${label}" "${rank}" "${alpha:-rank}" "${dropout}" "${targets}" "${peak_mem:-NA}" "${ckpt_bytes}" "${status}" >> "${summary_path}"

  if [[ "${status}" -ne 0 ]]; then
    echo "Stopping sweep after failed config ${label}; see ${log_path}" >&2
    exit "${status}"
  fi
done

echo "Sweep summary: ${summary_path}"
