#!/usr/bin/env bash
set -euo pipefail

# Additive LoRA-only RDPO launcher for one Wan2.2 I2V-A14B noise expert.
# Pair generation is handled by prepare_finebio_atomic_phase_wan22_rdpo_pairs.py.
#
# Initialize from the latest FineBio Step-2 v5 512x384 length curriculum:
# base Wan2.2 -> <=121f -> <=161f -> <=337f.  The immutable stage-3 LoRA pin is
# fused into the fixed reference, and RDPO trains only a fresh rank-128 LoRA.
# RDPO does not report beta; RDPO_BETA=500 is an explicit Flow-DPO starting
# point, not a claimed paper hyperparameter.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"
INHERITED_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

source "${REPO_ROOT}/examples/wanvideo/biolab_lora/biolab_profile.sh"
biolab_export_runpod_cuda_default
if [[ -z "${INHERITED_CUDA_VISIBLE_DEVICES}" ]]; then
  export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5"
fi

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

require_file() {
  [[ -f "$1" && -s "$1" ]] || die "Missing or empty file: $1"
}

require_positive_integer() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer; got $2"
}

discover_latest_exact_state() {
  local candidate name step
  local best_step=-1
  local best_path=""
  shopt -s nullglob
  for candidate in "${OUTPUT_PATH}"/training_state-step-*; do
    [[ -d "${candidate}" ]] || continue
    [[ -f "${candidate}/manifest.json" && -f "${candidate}/COMPLETE.json" ]] \
      || continue
    name="${candidate##*/}"
    step="${name#training_state-step-}"
    [[ "${step}" =~ ^[0-9]+$ ]] || continue
    if (( 10#${step} > best_step )); then
      best_step=$((10#${step}))
      best_path="${candidate}"
    fi
  done
  shopt -u nullglob
  printf '%s\n' "${best_path}"
}

MODEL_BASE="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/models}"
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-I2V-A14B}"
MODEL_PROVENANCE_MANIFEST="${MODEL_PROVENANCE_MANIFEST:-}"
MODEL_PROVENANCE_SHA256="${MODEL_PROVENANCE_SHA256:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_BASE}/${MODEL_ID}/google/umt5-xxl}"
DATASET_ROOT="${DATASET_ROOT:-/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1}"
REAL_METADATA="${REAL_METADATA:-${DATASET_ROOT}/curriculum_length_121_161_337_v1/metadata_train_le337.csv}"
PAIR_ROOT="${PAIR_ROOT:-${REPO_ROOT}/outputs/wan22_rdpo_pairs/iter1}"
PAIR_METADATA="${PAIR_METADATA:-${PAIR_ROOT}/metadata.jsonl}"
S3_ROOT="${S3_ROOT:-${MODEL_BASE}/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"
INITIAL_RDPO_LORA="${INITIAL_RDPO_LORA:-}"

case "${WAN_NOISE_STAGE}" in
  high|high_noise)
    WAN_NOISE_STAGE="high"
    DIFFUSION_PATTERN="high_noise_model/diffusion_pytorch_model*.safetensors"
    PRESET_SFT_LORA="${PRESET_SFT_LORA:-${S3_ROOT}/high_noise/stage3_le337f/step-816.safetensors}"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-0.358}"
    ;;
  low|low_noise)
    WAN_NOISE_STAGE="low"
    DIFFUSION_PATTERN="low_noise_model/diffusion_pytorch_model*.safetensors"
    PRESET_SFT_LORA="${PRESET_SFT_LORA:-${S3_ROOT}/low_noise/stage3_le337f/step-816.safetensors}"
    MIN_TIMESTEP_BOUNDARY="${MIN_TIMESTEP_BOUNDARY:-0.358}"
    MAX_TIMESTEP_BOUNDARY="${MAX_TIMESTEP_BOUNDARY:-1}"
    ;;
  *) die "WAN_NOISE_STAGE must be high or low; got ${WAN_NOISE_STAGE}" ;;
esac

OUTPUT_PATH="${OUTPUT_PATH:-${MODEL_BASE}/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_rdpo_v1/${WAN_NOISE_STAGE}_noise/iter1}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml}"
RDPO_BETA="${RDPO_BETA:-500}"
RDPO_LIKELIHOOD_SCALE="${RDPO_LIKELIHOOD_SCALE:-0.5}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-${LORA_RANK}}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
OPTIMIZER_STEPS_PER_EPOCH="${OPTIMIZER_STEPS_PER_EPOCH:-0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SAVE_STEPS="${SAVE_STEPS:-0}"
SAVE_EPOCH_CHECKPOINTS="${SAVE_EPOCH_CHECKPOINTS:-0}"
SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE:-1}"
SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS:-25}"
MAX_TRAINING_STATES="${MAX_TRAINING_STATES:-2}"
RESUME_TRAINING_STATE="${RESUME_TRAINING_STATE:-auto}"
TRAIN_SEED="${TRAIN_SEED:-17}"
DATA_SEED="${DATA_SEED:-${TRAIN_SEED}}"
NUM_FRAMES="${NUM_FRAMES:-337}"
HEIGHT="${HEIGHT:-384}"
WIDTH="${WIDTH:-512}"
MAX_PIXELS="${MAX_PIXELS:-196608}"
FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING:-1}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-1}"
# Match the most recent Step-2 curriculum S3 policy: short/medium clips stay
# entirely on GPU, while synchronized batches at 297+ frames offload saved
# activation checkpoints to CPU for long-clip memory headroom.
USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"
GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-297}"
VERIFY_PAIR_HASHES="${VERIFY_PAIR_HASHES:-0}"
DRY_RUN="${DRY_RUN:-0}"

for value in "${LORA_RANK}" "${LORA_ALPHA}" "${GRADIENT_ACCUMULATION_STEPS}" "${NUM_EPOCHS}" "${NUM_FRAMES}"; do
  require_positive_integer "integer setting" "${value}"
done
(( 10#${LORA_ALPHA} == 10#${LORA_RANK} )) \
  || die "LORA_ALPHA must equal LORA_RANK for scale-1 adapter fusion"
for setting in SAVE_STEPS SAVE_TRAINING_STATE_STEPS MAX_TRAINING_STATES; do
  value="${!setting}"
  [[ "${value}" =~ ^[0-9]+$ ]] || die "${setting} must be nonnegative; got ${value}"
done
for boolean_setting in FRAME_BUCKETED_SAMPLING USE_GRADIENT_CHECKPOINTING USE_GRADIENT_CHECKPOINTING_OFFLOAD SAVE_EPOCH_CHECKPOINTS SAVE_TRAINING_STATE VERIFY_PAIR_HASHES DRY_RUN; do
  value="${!boolean_setting}"
  [[ "${value}" == 0 || "${value}" == 1 ]] \
    || die "${boolean_setting} must be 0 or 1; got ${value}"
done
[[ "${OPTIMIZER_STEPS_PER_EPOCH}" =~ ^[0-9]+$ ]] \
  || die "OPTIMIZER_STEPS_PER_EPOCH must be nonnegative"
[[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" == 0 || "${USE_GRADIENT_CHECKPOINTING}" == 1 ]] \
  || die "gradient-checkpoint CPU offload requires gradient checkpointing"
if [[ -n "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" ]]; then
  require_positive_integer \
    "GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES" \
    "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}"
  (( (GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES - 1) % 4 == 0 )) \
    || die "GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES must satisfy 4n+1"
  (( GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES <= NUM_FRAMES )) \
    || die "GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES must not exceed NUM_FRAMES"
  [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" == 1 ]] \
    || die "GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES requires checkpoint offload"
fi

[[ -n "${MODEL_PROVENANCE_MANIFEST}" ]] || die "MODEL_PROVENANCE_MANIFEST is required"
require_file "${MODEL_PROVENANCE_MANIFEST}"
[[ "${MODEL_PROVENANCE_SHA256}" =~ ^[0-9a-fA-F]{64}$ ]] \
  || die "MODEL_PROVENANCE_SHA256 must be exactly 64 hexadecimal characters"
require_file "${REAL_METADATA}"
require_file "${PAIR_METADATA}"
require_file "${PAIR_ROOT}/PAIR_GENERATION_COMPLETE.json"
require_file "${PRESET_SFT_LORA}"
[[ -d "${TOKENIZER_PATH}" ]] || die "Missing tokenizer: ${TOKENIZER_PATH}"
[[ -f "${ACCELERATE_CONFIG}" ]] || die "Missing accelerate config: ${ACCELERATE_CONFIG}"
RESOLVED_RESUME_TRAINING_STATE=""
if [[ "${DRY_RUN}" != 1 ]]; then
  OUTPUT_NONEMPTY=0
  if [[ -d "${OUTPUT_PATH}" ]] \
    && find "${OUTPUT_PATH}" -mindepth 1 -print -quit | grep -q .; then
    OUTPUT_NONEMPTY=1
  fi
  case "${RESUME_TRAINING_STATE}" in
    auto)
      if [[ "${OUTPUT_NONEMPTY}" == 1 ]]; then
        RESOLVED_RESUME_TRAINING_STATE="$(discover_latest_exact_state)"
        [[ -n "${RESOLVED_RESUME_TRAINING_STATE}" ]] \
          || die "Non-empty output has no complete exact state: ${OUTPUT_PATH}"
      fi
      ;;
    none|"") ;;
    *) RESOLVED_RESUME_TRAINING_STATE="${RESUME_TRAINING_STATE}" ;;
  esac
  if [[ "${OUTPUT_NONEMPTY}" == 1 && -z "${RESOLVED_RESUME_TRAINING_STATE}" ]]; then
    die "Refusing non-empty output without exact resume: ${OUTPUT_PATH}"
  fi
fi
if [[ -n "${RESOLVED_RESUME_TRAINING_STATE}" ]]; then
  if [[ -n "${INITIAL_RDPO_LORA}" ]]; then
    [[ "${RESUME_TRAINING_STATE}" == auto ]] \
      || die "INITIAL_RDPO_LORA is allowed only with automatic exact resume"
    # Automatic retries keep the fresh-run environment unchanged. The trainer
    # treats this as a path/hash lineage assertion, never as current weights.
    require_file "${INITIAL_RDPO_LORA}"
  fi
  require_file "${RESOLVED_RESUME_TRAINING_STATE}/manifest.json"
  require_file "${RESOLVED_RESUME_TRAINING_STATE}/COMPLETE.json"
  require_file "${RESOLVED_RESUME_TRAINING_STATE}/lora.safetensors"
elif [[ -n "${INITIAL_RDPO_LORA}" ]]; then
  require_file "${INITIAL_RDPO_LORA}"
fi

biolab_activate_env
export DIFFSYNTH_MODEL_BASE_PATH="${MODEL_BASE}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED="${TRAIN_SEED}"
if [[ "${BIOLAB_SERVER_PROFILE}" == runpod ]]; then
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
fi

MODEL_CONFIGS="${MODEL_ID}:${DIFFUSION_PATTERN},${MODEL_ID}:models_t5_umt5-xxl-enc-bf16.pth,${MODEL_ID}:Wan2.1_VAE.pth"
TRAINER="examples/wanvideo/biolab_lora/train_finebio_atomic_phase_wan22_rdpo_lora.py"
TRAIN_ARGS=(
  --dataset_base_path "${DATASET_ROOT}"
  --dataset_metadata_path "${REAL_METADATA}"
  --data_file_keys video
  --pair_metadata_path "${PAIR_METADATA}"
  --model_provenance_manifest "${MODEL_PROVENANCE_MANIFEST}"
  --model_provenance_sha256 "${MODEL_PROVENANCE_SHA256}"
  --model_id_with_origin_paths "${MODEL_CONFIGS}"
  --tokenizer_path "${TOKENIZER_PATH}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --max_pixels "${MAX_PIXELS}"
  --num_frames "${NUM_FRAMES}"
  --dataset_repeat 1
  --dataset_num_workers 0
  --batch_size 1
  --num_epochs "${NUM_EPOCHS}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --optimizer_steps_per_epoch "${OPTIMIZER_STEPS_PER_EPOCH}"
  --learning_rate "${LEARNING_RATE}"
  --weight_decay "${WEIGHT_DECAY}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --rdpo_beta "${RDPO_BETA}"
  --rdpo_likelihood_scale "${RDPO_LIKELIHOOD_SCALE}"
  --seed "${TRAIN_SEED}"
  --data_seed "${DATA_SEED}"
  --output_path "${OUTPUT_PATH}"
  --max_training_states "${MAX_TRAINING_STATES}"
  --remove_prefix_in_ckpt pipe.dit.
  --lora_base_model dit
  --lora_target_modules "${LORA_TARGET_MODULES}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
  --preset_lora_path "${PRESET_SFT_LORA}"
  --preset_lora_model dit
  --extra_inputs input_image
  --min_timestep_boundary "${MIN_TIMESTEP_BOUNDARY}"
  --max_timestep_boundary "${MAX_TIMESTEP_BOUNDARY}"
  --enable_csv_log
  --no_redirect_common_files
)
if (( SAVE_STEPS > 0 )); then
  TRAIN_ARGS+=(--save_steps "${SAVE_STEPS}")
fi
if [[ "${SAVE_EPOCH_CHECKPOINTS}" == 1 ]]; then
  TRAIN_ARGS+=(--save_epoch_checkpoints)
fi
if [[ "${SAVE_TRAINING_STATE}" == 1 ]]; then
  TRAIN_ARGS+=(--save_training_state)
fi
if (( SAVE_TRAINING_STATE_STEPS > 0 )); then
  TRAIN_ARGS+=(--save_training_state_steps "${SAVE_TRAINING_STATE_STEPS}")
fi
if [[ -n "${RESOLVED_RESUME_TRAINING_STATE}" ]]; then
  TRAIN_ARGS+=(--resume_training_state "${RESOLVED_RESUME_TRAINING_STATE}")
  if [[ -n "${INITIAL_RDPO_LORA}" ]]; then
    TRAIN_ARGS+=(--expected_initial_rdpo_lora "${INITIAL_RDPO_LORA}")
  fi
elif [[ -n "${INITIAL_RDPO_LORA}" ]]; then
  TRAIN_ARGS+=(--lora_checkpoint "${INITIAL_RDPO_LORA}")
fi
if [[ "${FRAME_BUCKETED_SAMPLING}" == 1 ]]; then
  TRAIN_ARGS+=(--frame_bucketed_sampling)
fi
if [[ "${USE_GRADIENT_CHECKPOINTING}" == 1 ]]; then
  TRAIN_ARGS+=(--use_gradient_checkpointing)
else
  TRAIN_ARGS+=(--allow_disable_gradient_checkpointing)
fi
if [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" == 1 ]]; then
  TRAIN_ARGS+=(--use_gradient_checkpointing_offload)
fi
if [[ -n "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}" ]]; then
  TRAIN_ARGS+=(--gradient_checkpointing_offload_min_frames "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES}")
fi
if [[ "${VERIFY_PAIR_HASHES}" == 1 ]]; then
  TRAIN_ARGS+=(--verify_pair_hashes)
fi

if [[ "${FRAME_BUCKETED_SAMPLING}" == 1 ]]; then
  SAMPLER_SUMMARY="online_frame_bucket_global_groups"
else
  SAMPLER_SUMMARY="epoch_random_shuffle"
fi
printf 'stage=%s reference=%s pairs=%s beta=%s rank=%s lr=%s sampler=%s gc=%s gc_offload=%s gc_offload_min_frames=%s state_every=%s state_keep=%s resume=%s output=%s\n' \
  "${WAN_NOISE_STAGE}" "${PRESET_SFT_LORA}" "${PAIR_METADATA}" \
  "${RDPO_BETA}" "${LORA_RANK}" "${LEARNING_RATE}" \
  "${SAMPLER_SUMMARY}" "${USE_GRADIENT_CHECKPOINTING}" \
  "${USE_GRADIENT_CHECKPOINTING_OFFLOAD}" \
  "${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-none}" \
  "${SAVE_TRAINING_STATE_STEPS}" "${MAX_TRAINING_STATES}" \
  "${RESOLVED_RESUME_TRAINING_STATE:-fresh}" "${OUTPUT_PATH}"

if [[ "${DRY_RUN}" == 1 ]]; then
  exec python "${TRAINER}" "${TRAIN_ARGS[@]}" --dry_run "$@"
fi
exec accelerate launch --config_file "${ACCELERATE_CONFIG}" \
  "${TRAINER}" "${TRAIN_ARGS[@]}" "$@"
