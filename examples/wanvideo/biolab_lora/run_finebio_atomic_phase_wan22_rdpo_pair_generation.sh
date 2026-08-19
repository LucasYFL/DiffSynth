#!/usr/bin/env bash
set -euo pipefail

# Reproducible multi-GPU wrapper for RDPO pair plan/generation/verification.
# ACTION may be plan, generate, verify, or all.  Generation assigns one process
# per comma-separated PAIR_GPUS entry and deterministically frame-balances rows.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
INHERITED_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_export_runpod_cuda_default

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

require_file() {
  [[ -f "$1" && -s "$1" ]] || die "Missing or empty file: $1"
}

ACTION="${ACTION:-all}"
case "${ACTION}" in plan|generate|verify|all) ;; *) die "Invalid ACTION=${ACTION}" ;; esac

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_BASE}/${MODEL_ID}/google/umt5-xxl}"
DATASET_ROOT="${DATASET_ROOT:-/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1}"
SOURCE_METADATA="${SOURCE_METADATA:-${DATASET_ROOT}/curriculum_length_121_161_337_v1/metadata_train_le337.csv}"
PAIR_ROOT="${PAIR_ROOT:-${REPO_ROOT}/outputs/wan22_rdpo_pairs/iter1}"
STAGE="${STAGE:-iter1}"
S3_ROOT="${S3_ROOT:-${MODEL_BASE}/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731}"
PRESET_HIGH_LORA="${PRESET_HIGH_LORA:-${S3_ROOT}/high_noise/stage3_le337f/step-816.safetensors}"
PRESET_LOW_LORA="${PRESET_LOW_LORA:-${S3_ROOT}/low_noise/stage3_le337f/step-816.safetensors}"
CURRENT_RDPO_HIGH_LORA="${CURRENT_RDPO_HIGH_LORA:-}"
CURRENT_RDPO_LOW_LORA="${CURRENT_RDPO_LOW_LORA:-}"
TOTAL_STEPS="${TOTAL_STEPS:-50}"
REVERSE_STEPS="${REVERSE_STEPS:-42}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-4}"
MAX_PAIRS="${MAX_PAIRS:-8000}"
EXACT_NUM_FRAMES="${EXACT_NUM_FRAMES:-0}"
SEED="${SEED:-17}"
SELECTION_SEED="${SELECTION_SEED:-17}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SWITCH_DIT_BOUNDARY="${SWITCH_DIT_BOUNDARY:-0.9}"
VRAM_LIMIT="${VRAM_LIMIT:-80}"
# The shared RunPod profile intentionally exposes only the last GPU when the
# caller has not selected devices. Pair generation is a six-way production
# job, so retain an explicit caller selection but otherwise use all six H200s.
PAIR_GPUS="${PAIR_GPUS:-${INHERITED_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}}"
STORE_REAL_LATENT="${STORE_REAL_LATENT:-1}"
DECODE_AUDIT="${DECODE_AUDIT:-0}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

for boolean_setting in STORE_REAL_LATENT DECODE_AUDIT FORCE DRY_RUN; do
  value="${!boolean_setting}"
  [[ "${value}" == 0 || "${value}" == 1 ]] \
    || die "${boolean_setting} must be 0 or 1; got ${value}"
done
for integer_setting in TOTAL_STEPS REVERSE_STEPS CANDIDATE_COUNT MAX_PAIRS SEED SELECTION_SEED EXACT_NUM_FRAMES; do
  value="${!integer_setting}"
  [[ "${value}" =~ ^[0-9]+$ ]] || die "${integer_setting} must be nonnegative"
done
(( TOTAL_STEPS > 1 )) || die "TOTAL_STEPS must exceed 1"
(( REVERSE_STEPS > 0 && REVERSE_STEPS <= TOTAL_STEPS )) \
  || die "REVERSE_STEPS must be in 1..TOTAL_STEPS"
(( CANDIDATE_COUNT > 0 )) || die "CANDIDATE_COUNT must be positive"
[[ "${PAIR_GPUS}" =~ ^[0-9]+(,[0-9]+)*$ ]] \
  || die "PAIR_GPUS must be a comma-separated GPU list"
if [[ -n "${CURRENT_RDPO_HIGH_LORA}" && -z "${CURRENT_RDPO_LOW_LORA}" ]] \
  || [[ -z "${CURRENT_RDPO_HIGH_LORA}" && -n "${CURRENT_RDPO_LOW_LORA}" ]]; then
  die "CURRENT_RDPO_HIGH_LORA and CURRENT_RDPO_LOW_LORA must be set together"
fi

require_file "${SOURCE_METADATA}"
require_file "${PRESET_HIGH_LORA}"
require_file "${PRESET_LOW_LORA}"
[[ -d "${TOKENIZER_PATH}" ]] || die "Missing tokenizer: ${TOKENIZER_PATH}"
if [[ -n "${CURRENT_RDPO_HIGH_LORA}" ]]; then require_file "${CURRENT_RDPO_HIGH_LORA}"; fi
if [[ -n "${CURRENT_RDPO_LOW_LORA}" ]]; then require_file "${CURRENT_RDPO_LOW_LORA}"; fi

biolab_activate_env
export DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM=false

PAIR_SCRIPT="examples/wanvideo/biolab_lora/prepare_finebio_atomic_phase_wan22_rdpo_pairs.py"
COMMON_ARGS=(
  --pair-root "${PAIR_ROOT}"
  --stage "${STAGE}"
  --dataset-root "${DATASET_ROOT}"
  --source-metadata "${SOURCE_METADATA}"
  --model-base "${MODEL_BASE}"
  --model-id "${MODEL_ID}"
  --tokenizer "${TOKENIZER_PATH}"
  --preset-high-lora "${PRESET_HIGH_LORA}"
  --preset-low-lora "${PRESET_LOW_LORA}"
  --total-steps "${TOTAL_STEPS}"
  --reverse-steps "${REVERSE_STEPS}"
  --candidate-count "${CANDIDATE_COUNT}"
  --max-pairs "${MAX_PAIRS}"
  --exact-num-frames "${EXACT_NUM_FRAMES}"
  --seed "${SEED}"
  --selection-seed "${SELECTION_SEED}"
  --cfg-scale "${CFG_SCALE}"
  --sigma-shift "${SIGMA_SHIFT}"
  --switch-dit-boundary "${SWITCH_DIT_BOUNDARY}"
  --vram-limit "${VRAM_LIMIT}"
  --width 512
  --height 384
  --fps 16
  --rand-device cpu
  --device cuda
)
if [[ -n "${CURRENT_RDPO_HIGH_LORA}" ]]; then
  COMMON_ARGS+=(--current-rdpo-high-lora "${CURRENT_RDPO_HIGH_LORA}")
fi
if [[ -n "${CURRENT_RDPO_LOW_LORA}" ]]; then
  COMMON_ARGS+=(--current-rdpo-low-lora "${CURRENT_RDPO_LOW_LORA}")
fi
if [[ "${DECODE_AUDIT}" == 1 ]]; then COMMON_ARGS+=(--decode-audit); fi
if [[ "${STORE_REAL_LATENT}" == 0 ]]; then
  COMMON_ARGS+=(--omit-real-latent)
fi
if [[ "${FORCE}" == 1 ]]; then COMMON_ARGS+=(--force); fi

run_simple_action() {
  local action="$1"
  if [[ "${DRY_RUN}" == 1 ]]; then
    printf 'python %q --action %q' "${PAIR_SCRIPT}" "${action}"
    printf ' %q' "${COMMON_ARGS[@]}"
    printf '\n'
    return
  fi
  python "${PAIR_SCRIPT}" --action "${action}" "${COMMON_ARGS[@]}"
}

run_generation() {
  IFS=',' read -r -a gpu_ids <<<"${PAIR_GPUS}"
  local world_size="${#gpu_ids[@]}"
  local -a pids=()
  local rank
  if [[ "${DRY_RUN}" == 1 ]]; then
    for rank in "${!gpu_ids[@]}"; do
      printf 'CUDA_VISIBLE_DEVICES=%q python %q --action generate --rank %q --world-size %q' \
        "${gpu_ids[${rank}]}" "${PAIR_SCRIPT}" "${rank}" "${world_size}"
      printf ' %q' "${COMMON_ARGS[@]}"
      printf '\n'
    done
    return
  fi
  for rank in "${!gpu_ids[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpu_ids[${rank}]}" python "${PAIR_SCRIPT}" \
      --action generate --rank "${rank}" --world-size "${world_size}" \
      "${COMMON_ARGS[@]}" >>"${PAIR_ROOT}/generate-rank-${rank}.log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for rank in "${!pids[@]}"; do
    if ! wait "${pids[${rank}]}"; then
      printf 'generation rank %s failed; see %s/generate-rank-%s.log\n' \
        "${rank}" "${PAIR_ROOT}" "${rank}" >&2
      failed=1
    fi
  done
  (( failed == 0 )) || exit 1
}

printf 'action=%s stage=%s pairs=%s reverse=%s/%s K=%s GPUs=%s store_real_latent=%s\n' \
  "${ACTION}" "${STAGE}" "${PAIR_ROOT}" "${REVERSE_STEPS}" \
  "${TOTAL_STEPS}" "${CANDIDATE_COUNT}" "${PAIR_GPUS}" "${STORE_REAL_LATENT}"

case "${ACTION}" in
  plan) run_simple_action plan ;;
  generate) run_generation ;;
  verify) run_simple_action verify ;;
  all)
    run_simple_action plan
    if [[ "${DRY_RUN}" != 1 ]]; then mkdir -p "${PAIR_ROOT}"; fi
    run_generation
    run_simple_action verify
    ;;
esac
