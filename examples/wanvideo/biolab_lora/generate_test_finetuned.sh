#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

HIGH_LORA="${HIGH_LORA:-${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_rank128_6gpu_1epoch_401f_high_gc_offload_nvls0/step-613.safetensors}"
LOW_LORA="${LOW_LORA:-${REPO_ROOT}/models/train/biolab_wan22_i2v_a14b_rank128_6gpu_1epoch_401f_low_gc_offload_nvls0/step-613.safetensors}"

exec "${REPO_ROOT}/examples/wanvideo/biolab_lora/generate_test_comparison.sh" \
  --variants lora \
  --source-datasets finebio,lsv \
  --samples-per-source 10 \
  --lora-high-path "${HIGH_LORA}" \
  --lora-low-path "${LOW_LORA}" \
  "$@"
