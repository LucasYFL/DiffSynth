#!/usr/bin/env bash
set -euo pipefail

# Additive volatile-storage entry point. The normal RDPO production launcher is
# unchanged. This wrapper puts its pairs/training roots in /dev/shm and promotes
# only verified iteration-3 high/low adapters to the durable network volume.
#
# Static validation (does not launch GPUs):
#   DRY_RUN=1 ACTION=run bash "$0"
# Production/resume while the marked tmpfs tree persists:
#   ACTION=run bash "$0"
# Durable status, including after successful promotion and tmpfs loss:
#   ACTION=status bash "$0"
# Read-only status for the already-running unmarked attempt (never delegates):
#   ACTION=status-existing bash "$0"
# Promotion of that attempt after its signed completion exists (never delegates):
#   ACTION=promote-existing bash "$0"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
WRAPPER="${RDPO_TMPFS_PIPELINE_SCRIPT:-${REPO_ROOT}/examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_rdpo_tmpfs_pipeline.py}"
RUN_NAME="finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_rdpo_paper_schedule_v1_20260804_tmpfs_v1"
TMPFS_RUN_ROOT="${TMPFS_RUN_ROOT:-/dev/shm/${RUN_NAME}/attempt-0001}"
JOB_ROOT="${JOB_ROOT:-/workspace/yifu/job_logs/${RUN_NAME}}"
FINAL_ROOT="${FINAL_ROOT:-${REPO_ROOT}/models/train/${RUN_NAME}_final}"
EXISTING_TMPFS_RUN_ROOT="${EXISTING_TMPFS_RUN_ROOT:-/dev/shm/yifu_wan22_rdpo_paper_schedule_v1_20260804/attempt1}"
EXISTING_PAIR_OUTPUT_ROOT="${EXISTING_PAIR_OUTPUT_ROOT:-${EXISTING_TMPFS_RUN_ROOT}/pairs}"
EXISTING_TRAIN_OUTPUT_ROOT="${EXISTING_TRAIN_OUTPUT_ROOT:-${EXISTING_TMPFS_RUN_ROOT}/train}"
EXISTING_INNER_JOB_ROOT="${EXISTING_INNER_JOB_ROOT:-/workspace/yifu/job_logs/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_rdpo_paper_schedule_v1_20260804_tmpfs_attempt1}"
EXISTING_FINAL_ROOT="${EXISTING_FINAL_ROOT:-${REPO_ROOT}/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_rdpo_paper_schedule_v1_20260804_tmpfs_attempt1_final}"
ACTION="${ACTION:-run}"
DRY_RUN="${DRY_RUN:-0}"

[[ -x "${PYTHON}" ]] || { printf 'ERROR: missing Python: %s\n' "${PYTHON}" >&2; exit 2; }
[[ -f "${WRAPPER}" && -s "${WRAPPER}" ]] \
  || { printf 'ERROR: missing tmpfs wrapper: %s\n' "${WRAPPER}" >&2; exit 2; }
case "${ACTION}" in run|status|provenance|status-existing|promote-existing) ;; *) printf 'ERROR: invalid ACTION=%s\n' "${ACTION}" >&2; exit 2 ;; esac
[[ "${DRY_RUN}" == 0 || "${DRY_RUN}" == 1 ]] \
  || { printf 'ERROR: DRY_RUN must be 0 or 1\n' >&2; exit 2; }

if [[ "${ACTION}" == status-existing || "${ACTION}" == promote-existing ]]; then
  args=(
    --action "${ACTION}"
    --tmpfs-run-root "${EXISTING_TMPFS_RUN_ROOT}"
    --pair-output-root "${EXISTING_PAIR_OUTPUT_ROOT}"
    --train-output-root "${EXISTING_TRAIN_OUTPUT_ROOT}"
    --job-root "${EXISTING_INNER_JOB_ROOT}"
    --final-root "${EXISTING_FINAL_ROOT}"
  )
else
  args=(
    --action "${ACTION}"
    --tmpfs-run-root "${TMPFS_RUN_ROOT}"
    --job-root "${JOB_ROOT}"
    --final-root "${FINAL_ROOT}"
  )
fi
if [[ "${DRY_RUN}" == 1 ]]; then args+=(--dry-run); fi
exec "${PYTHON}" "${WRAPPER}" "${args[@]}" "$@"
