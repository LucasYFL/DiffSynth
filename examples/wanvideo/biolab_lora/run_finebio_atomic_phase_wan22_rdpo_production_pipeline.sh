#!/usr/bin/env bash
set -euo pipefail

# Thin entry point for the restart-safe three-iteration FineBio Wan2.2 RDPO
# pipeline. The Python orchestrator owns all phase gates, receipts, and logs.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
PIPELINE="${RDPO_PIPELINE_SCRIPT:-${REPO_ROOT}/examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_rdpo_production_pipeline.py}"
MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
DATASET_ROOT="${DATASET_ROOT:-/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1}"
CURRICULUM_ROOT="${DATASET_ROOT}/curriculum_length_121_161_337_v1"
S3_ROOT="${S3_ROOT:-${MODEL_BASE}/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731}"
RUN_NAME="finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_rdpo_paper_schedule_v1_20260804"
PAIR_OUTPUT_ROOT="${PAIR_OUTPUT_ROOT:-${REPO_ROOT}/outputs/${RUN_NAME}/pairs}"
TRAIN_OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT:-${MODEL_BASE}/train/${RUN_NAME}}"
JOB_ROOT="${JOB_ROOT:-/workspace/yifu/job_logs/${RUN_NAME}}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml}"
RDPO_GPUS="${RDPO_GPUS:-0,1,2,3,4,5}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-4}"
VRAM_LIMIT="${VRAM_LIMIT:-80}"
STATE_STEPS="${STATE_STEPS:-25}"
ACTION="${ACTION:-run}"
DRY_RUN="${DRY_RUN:-0}"

[[ -x "${PYTHON}" ]] || { printf 'ERROR: missing Python: %s\n' "${PYTHON}" >&2; exit 2; }
[[ -f "${PIPELINE}" && -s "${PIPELINE}" ]] \
  || { printf 'ERROR: missing pipeline: %s\n' "${PIPELINE}" >&2; exit 2; }
[[ "${DRY_RUN}" == 0 || "${DRY_RUN}" == 1 ]] \
  || { printf 'ERROR: DRY_RUN must be 0 or 1\n' >&2; exit 2; }
case "${ACTION}" in
  run|status|provenance) ;;
  *) printf 'ERROR: ACTION must be run, status, or provenance\n' >&2; exit 2 ;;
esac

args=(
  --action "${ACTION}"
  --gpus "${RDPO_GPUS}"
  --candidate-count "${CANDIDATE_COUNT}"
  --vram-limit "${VRAM_LIMIT}"
  --state-steps "${STATE_STEPS}"
  --python "${PYTHON}"
  --dataset-root "${DATASET_ROOT}"
  --metadata "${CURRICULUM_ROOT}/metadata_train_le337.csv"
  --curriculum-manifest "${CURRICULUM_ROOT}/CURRICULUM_MANIFEST.json"
  --model-base "${MODEL_BASE}"
  --s3-root "${S3_ROOT}"
  --accelerate-config "${ACCELERATE_CONFIG}"
  --pair-output-root "${PAIR_OUTPUT_ROOT}"
  --train-output-root "${TRAIN_OUTPUT_ROOT}"
  --job-root "${JOB_ROOT}"
)
if [[ "${DRY_RUN}" == 1 ]]; then
  args+=(--dry-run)
fi
exec "${PYTHON}" "${PIPELINE}" "${args[@]}" "$@"
