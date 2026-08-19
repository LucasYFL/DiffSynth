#!/usr/bin/env bash
set -euo pipefail

# Rank-256 FineBio atomic-phase recipe. This wrapper is intentionally separate
# from the completed rank-128 run so review/testing cannot overwrite it.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BASE_LAUNCHER="${REPO_ROOT}/examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora.sh"

if [[ "${DRY_RUN:-0}" != "1" && "${APPROVE_R256_LAUNCH:-0}" != "1" ]]; then
  printf 'Rank-256 training is review-gated and has not been approved.\n' >&2
  printf 'Use DRY_RUN=1 for review, or APPROVE_R256_LAUNCH=1 only after explicit approval.\n' >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=1,2,3,4,5
export GLOBAL_BATCH_SIZE=5
export GRADIENT_ACCUMULATION_STEPS=1
export LORA_RANK=256
export LORA_ALPHA=256
export LORA_DROPOUT=0.05
export LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2
export LEARNING_RATE=1e-4
export WEIGHT_DECAY=0.01
export NUM_EPOCHS=1
export DATASET_REPEAT=1
export SAVE_STEPS=250
export VALIDATION_STEPS=250
export VALIDATION_NUM_BATCHES=32
export DATASET_NUM_WORKERS=0
export USE_GRADIENT_CHECKPOINTING=1
export USE_GRADIENT_CHECKPOINTING_OFFLOAD=1
export SAVE_TRAINING_STATE=1
export PREPARE_DATASET=0
export RUN_STAGES="high low"
export OUTPUT_ROOT="${REPO_ROOT}/models/train/finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_512x384_16fps_gbs5"
export RUN_ROOT="${REPO_ROOT}/outputs/finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_512x384_16fps_gbs5"

exec bash "${BASE_LAUNCHER}" "$@"
