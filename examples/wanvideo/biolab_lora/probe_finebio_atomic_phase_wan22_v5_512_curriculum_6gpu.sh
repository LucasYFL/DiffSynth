#!/usr/bin/env bash
set -euo pipefail

# Two-step, six-GPU memory/throughput launch gate for the 512x384 v5
# length-curriculum datasets.  This script is deliberately inert unless
# EXECUTE_PROBES=1 is supplied.  It never removes or reuses an artifact path.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

TRAIN="${REPO_ROOT}/examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml}"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv-biolab-wan/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-}"
CURRICULUM_DIR_NAME="${CURRICULUM_DIR_NAME:-curriculum_length_121_161_337_v1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
EXECUTE_PROBES="${EXECUTE_PROBES:-0}"

HEADROOM_GATE_MIB="${HEADROOM_GATE_MIB:-10240}"
MAX_INITIAL_GPU_MEMORY_MIB="${MAX_INITIAL_GPU_MEMORY_MIB:-4096}"
MAX_INITIAL_GPU_UTILIZATION_PCT="${MAX_INITIAL_GPU_UTILIZATION_PCT:-10}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
MONITOR_INTERVAL_SECONDS="${MONITOR_INTERVAL_SECONDS:-0.5}"
GPU_RELEASE_TIMEOUT_SECONDS="${GPU_RELEASE_TIMEOUT_SECONDS:-120}"

TRAIN_SEED="${TRAIN_SEED:-17}"
DATA_SEED="${DATA_SEED:-17}"
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WAN_NOISE_STAGE="${WAN_NOISE_STAGE:-high}"

DEFAULT_ARTIFACT_BASE="/workspace/yifu/job_logs/finebio_v5_512_curriculum_6gpu_probes"
ARTIFACT_BASE="${ARTIFACT_BASE:-${DEFAULT_ARTIFACT_BASE}}"
PROBE_RUN_ID="${PROBE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${ARTIFACT_BASE}/${PROBE_RUN_ID}}"

print_plan() {
  cat <<EOF
FineBio v5 512x384 curriculum memory gate (no training launched)

Primary probes:
  stage1 <=121: 12-row metadata_probe_121.csv, 2 global steps, no GC, no activation offload
  stage2 <=161: 12-row metadata_probe_161.csv, 2 global steps, no GC, no activation offload
  stage3 <=337: 12 longest rows in metadata_probe_333.csv, 2 global steps,
                GC enabled, no activation offload
  all stages:   production loader NUM_FRAMES=337; metadata controls real length

Fallback ladders:
  stage1: GC -> GC plus adaptive activation offload at 121 frames
  stage2: GC -> GC plus adaptive activation offload at 161 frames
  stage3: GC plus adaptive activation offload at 297 frames

Every accepted configuration must finish exactly two optimizer steps, write
an exactly 800-key step-2.safetensors, and retain at least
${HEADROOM_GATE_MIB} MiB sampled headroom on every selected GPU.  Stage 2
loads the accepted Stage-1 checkpoint and Stage 3 loads the accepted Stage-2
checkpoint; the trainer log must prove that each 800-key transition loaded.
A longer primary configuration is skipped
when the same memory mode has already failed this gate at a shorter length.
Unexpected non-OOM runtime failures stop the sweep instead of being hidden by
a fallback.  Model CPU offload is never enabled.

To execute after the 512x384 dataset and probe metadata are finalized:
  DATASET_ROOT=/absolute/path/to/finalized_512x384_v5 \\
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \\
  EXECUTE_PROBES=1 \\
  bash examples/wanvideo/biolab_lora/probe_finebio_atomic_phase_wan22_v5_512_curriculum_6gpu.sh

Outputs (new path required): ${ARTIFACT_ROOT}
Selected launcher flags:     ${ARTIFACT_ROOT}/selected_config.env
Attempt summary:             ${ARTIFACT_ROOT}/probe_results.tsv
EOF
}

require_boolean() {
  local name="$1"
  local value="${!name}"
  if [[ "${value}" != "0" && "${value}" != "1" ]]; then
    printf '%s must be 0 or 1; got %s.\n' "${name}" "${value}" >&2
    exit 2
  fi
}

require_positive_integer() {
  local name="$1"
  local value="${!name}"
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer; got %s.\n' "${name}" "${value}" >&2
    exit 2
  fi
}

for boolean_name in EXECUTE_PROBES ALLOW_BUSY_GPUS; do
  require_boolean "${boolean_name}"
done
for positive_name in \
  HEADROOM_GATE_MIB MAX_INITIAL_GPU_MEMORY_MIB \
  GPU_RELEASE_TIMEOUT_SECONDS TRAIN_SEED DATA_SEED LORA_RANK LORA_ALPHA; do
  require_positive_integer "${positive_name}"
done
if [[ ! "${MAX_INITIAL_GPU_UTILIZATION_PCT}" =~ ^[0-9]+$ ]] \
  || (( MAX_INITIAL_GPU_UTILIZATION_PCT > 100 )); then
  printf 'MAX_INITIAL_GPU_UTILIZATION_PCT must be an integer in 0..100; got %s.\n' \
    "${MAX_INITIAL_GPU_UTILIZATION_PCT}" >&2
  exit 2
fi
if [[ ! "${MONITOR_INTERVAL_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
  || [[ "${MONITOR_INTERVAL_SECONDS}" == "0" ]] \
  || [[ "${MONITOR_INTERVAL_SECONDS}" == "0.0" ]]; then
  printf 'MONITOR_INTERVAL_SECONDS must be positive; got %s.\n' \
    "${MONITOR_INTERVAL_SECONDS}" >&2
  exit 2
fi
if [[ ! "${PROBE_RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  printf 'PROBE_RUN_ID contains unsafe path characters: %s\n' "${PROBE_RUN_ID}" >&2
  exit 2
fi
case "${WAN_NOISE_STAGE}" in
  high|low) ;;
  *)
    printf 'WAN_NOISE_STAGE must be high or low; got %s.\n' \
      "${WAN_NOISE_STAGE}" >&2
    exit 2
    ;;
esac

if [[ "${EXECUTE_PROBES}" != "1" ]]; then
  print_plan
  exit 0
fi

if [[ -z "${DATASET_ROOT}" || "${DATASET_ROOT}" != /* ]]; then
  printf 'DATASET_ROOT must be an explicit absolute finalized 512x384 v5 path.\n' >&2
  exit 2
fi
if [[ ! -d "${DATASET_ROOT}" ]]; then
  printf 'Missing DATASET_ROOT: %s\n' "${DATASET_ROOT}" >&2
  exit 2
fi
CURRICULUM_ROOT="${DATASET_ROOT}/${CURRICULUM_DIR_NAME}"
PROBE_121="${CURRICULUM_ROOT}/metadata_probe_121.csv"
PROBE_161="${CURRICULUM_ROOT}/metadata_probe_161.csv"
PROBE_333="${CURRICULUM_ROOT}/metadata_probe_333.csv"

if [[ ! -x "${PYTHON}" ]]; then
  printf 'Missing executable Python environment: %s\n' "${PYTHON}" >&2
  exit 2
fi
for required_file in \
  "${TRAIN}" "${ACCELERATE_CONFIG}" \
  "${PROBE_121}" "${PROBE_161}" "${PROBE_333}"; do
  if [[ ! -f "${required_file}" ]]; then
    printf 'Missing required file: %s\n' "${required_file}" >&2
    exit 2
  fi
done
for required_command in nvidia-smi ffprobe flock rg; do
  if ! command -v "${required_command}" >/dev/null 2>&1; then
    printf 'Missing required command: %s\n' "${required_command}" >&2
    exit 2
  fi
done

if [[ ! "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  printf 'CUDA_VISIBLE_DEVICES must be a comma-separated GPU list; got %s.\n' \
    "${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_IDS[@]} != 6 )); then
  printf 'The curriculum probe requires exactly six GPUs; got %s.\n' \
    "${#GPU_IDS[@]}" >&2
  exit 2
fi
declare -A SEEN_GPU_IDS=()
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ -n "${SEEN_GPU_IDS[${gpu_id}]:-}" ]]; then
    printf 'Duplicate GPU index in CUDA_VISIBLE_DEVICES: %s\n' "${gpu_id}" >&2
    exit 2
  fi
  SEEN_GPU_IDS["${gpu_id}"]=1
done

if [[ -e "${ARTIFACT_ROOT}" ]]; then
  printf 'Refusing to reuse existing probe artifact path: %s\n' \
    "${ARTIFACT_ROOT}" >&2
  exit 2
fi
mkdir -p "${ARTIFACT_BASE}"
exec 9>>"${ARTIFACT_BASE}/.six_gpu_probe.lock"
if ! flock -n 9; then
  printf 'Another six-GPU curriculum probe holds %s\n' \
    "${ARTIFACT_BASE}/.six_gpu_probe.lock" >&2
  exit 2
fi
mkdir -p "${ARTIFACT_ROOT}/attempts" "${ARTIFACT_ROOT}/outputs"

VALIDATION_LOG="${ARTIFACT_ROOT}/metadata_validation.txt"
"${PYTHON}" - \
  "${DATASET_ROOT}" "${PROBE_121}" "${PROBE_161}" "${PROBE_333}" \
  <<'PY' | tee "${VALIDATION_LOG}"
import csv
import json
import pathlib
import subprocess
import sys

dataset_root = pathlib.Path(sys.argv[1]).resolve()
specs = (
    ("stage1", pathlib.Path(sys.argv[2]), 121, 121, False),
    ("stage2", pathlib.Path(sys.argv[3]), 161, 161, True),
    ("stage3", pathlib.Path(sys.argv[4]), 333, 337, False),
)
required = {
    "video",
    "input_image",
    "clip_id",
    "num_frames",
    "processed_fps",
    "output_width",
    "output_height",
}


def resolve_media(relative):
    path = pathlib.Path(relative)
    if path.is_absolute():
        raise ValueError(f"media path must be dataset-relative: {relative}")
    resolved = (dataset_root / path).resolve()
    try:
        resolved.relative_to(dataset_root)
    except ValueError as exc:
        raise ValueError(f"media path escapes DATASET_ROOT: {relative}") from exc
    if not resolved.is_file():
        raise ValueError(f"missing media: {resolved}")
    return resolved


def probe_stream(path, count_frames=False):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    if count_frames:
        command.append("-count_frames")
    command += [
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    payload = json.loads(subprocess.check_output(command, text=True))
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    return streams[0]


for stage, metadata_path, probe_limit, loader_ceiling, exact_limit in specs:
    with metadata_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required.difference(reader.fieldnames or []))
            raise ValueError(f"{metadata_path}: missing columns {missing}")
        rows = list(reader)
    if len(rows) != 12:
        raise ValueError(f"{metadata_path}: expected exactly 12 rows, got {len(rows)}")

    clip_ids = [row["clip_id"] for row in rows]
    videos = [row["video"] for row in rows]
    if len(set(clip_ids)) != 12 or len(set(videos)) != 12:
        raise ValueError(f"{metadata_path}: probe rows must be unique")

    frame_counts = []
    for row in rows:
        frames = int(row["num_frames"])
        frame_counts.append(frames)
        if frames < 81 or (frames - 1) % 4:
            raise ValueError(
                f"{metadata_path}: invalid real-frame count {frames} for {row['clip_id']}"
            )
        if frames > probe_limit or frames > loader_ceiling:
            raise ValueError(
                f"{metadata_path}: {frames} exceeds probe/loader ceiling for {stage}"
            )
        if exact_limit and frames != probe_limit:
            raise ValueError(
                f"{metadata_path}: {stage} requires exact-{probe_limit} rows"
            )
        if int(row["output_width"]) != 512 or int(row["output_height"]) != 384:
            raise ValueError(
                f"{metadata_path}: metadata is not 512x384 for {row['clip_id']}"
            )
        if abs(float(row["processed_fps"]) - 16.0) > 1e-9:
            raise ValueError(
                f"{metadata_path}: metadata is not 16 FPS for {row['clip_id']}"
            )

        video_path = resolve_media(row["video"])
        video = probe_stream(video_path, count_frames=True)
        if (int(video["width"]), int(video["height"])) != (512, 384):
            raise ValueError(f"{video_path}: decoded dimensions are not 512x384")
        numerator, denominator = map(int, video["r_frame_rate"].split("/"))
        if denominator == 0 or abs(numerator / denominator - 16.0) > 1e-9:
            raise ValueError(f"{video_path}: stream FPS is not 16")
        decoded_frames = video.get("nb_read_frames") or video.get("nb_frames")
        if decoded_frames in (None, "N/A") or int(decoded_frames) != frames:
            raise ValueError(
                f"{video_path}: decoded {decoded_frames} frames, metadata says {frames}"
            )

        image_path = resolve_media(row["input_image"])
        image = probe_stream(image_path)
        if (int(image["width"]), int(image["height"])) != (512, 384):
            raise ValueError(f"{image_path}: conditioning image is not 512x384")

    if max(frame_counts) != probe_limit:
        raise ValueError(
            f"{metadata_path}: maximum {max(frame_counts)} does not hit {probe_limit}"
        )
    print(
        f"{stage}\trows=12\tframes={','.join(map(str, frame_counts))}"
        f"\ttotal_frames={sum(frame_counts)}\tloader_ceiling={loader_ceiling}"
    )
PY

# Record immutable provenance before touching a GPU.
{
  printf 'dataset_root=%s\n' "${DATASET_ROOT}"
  printf 'curriculum_root=%s\n' "${CURRICULUM_ROOT}"
  printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"
  printf 'headroom_gate_mib=%s\n' "${HEADROOM_GATE_MIB}"
  printf 'monitor_interval_seconds=%s\n' "${MONITOR_INTERVAL_SECONDS}"
  printf 'train_seed=%s\n' "${TRAIN_SEED}"
  printf 'data_seed=%s\n' "${DATA_SEED}"
  printf 'lora_rank=%s\n' "${LORA_RANK}"
  printf 'lora_alpha=%s\n' "${LORA_ALPHA}"
  printf 'noise_stage=%s\n' "${WAN_NOISE_STAGE}"
  printf 'git_head=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
  sha256sum "${PROBE_121}" "${PROBE_161}" "${PROBE_333}"
} >"${ARTIFACT_ROOT}/provenance.txt"

gpu_snapshot() {
  nvidia-smi \
    --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits
}

check_gpu_idle() {
  local context="$1"
  local respect_busy_override="${2:-1}"
  local snapshot
  local selected=0
  local bad=0
  snapshot="$(gpu_snapshot)"
  while IFS=',' read -r gpu used total util; do
    gpu="${gpu//[[:space:]]/}"
    used="${used//[[:space:]]/}"
    total="${total//[[:space:]]/}"
    util="${util//[[:space:]]/}"
    if [[ -z "${SEEN_GPU_IDS[${gpu}]:-}" ]]; then
      continue
    fi
    selected=$((selected + 1))
    if [[ ! "${used}" =~ ^[0-9]+$ || ! "${total}" =~ ^[0-9]+$ \
      || ! "${util}" =~ ^[0-9]+$ ]]; then
      printf '%s: non-numeric GPU telemetry for GPU %s.\n' \
        "${context}" "${gpu}" >&2
      bad=1
      continue
    fi
    if (( total < HEADROOM_GATE_MIB )); then
      printf '%s: GPU %s total memory %s MiB is below the headroom gate.\n' \
        "${context}" "${gpu}" "${total}" >&2
      bad=1
    fi
    if [[ "${respect_busy_override}" != "1" \
      || "${ALLOW_BUSY_GPUS}" != "1" ]] \
      && (( used > MAX_INITIAL_GPU_MEMORY_MIB \
        || util > MAX_INITIAL_GPU_UTILIZATION_PCT )); then
      printf '%s: GPU %s is busy (used=%s MiB, util=%s%%).\n' \
        "${context}" "${gpu}" "${used}" "${util}" >&2
      bad=1
    fi
  done <<<"${snapshot}"
  if (( selected != 6 )); then
    printf '%s: nvidia-smi exposed only %s of the six selected GPUs.\n' \
      "${context}" "${selected}" >&2
    bad=1
  fi
  return "${bad}"
}

wait_for_gpu_release() {
  local waited=0
  while ! check_gpu_idle "post-attempt GPU release" 0 >/dev/null 2>&1; do
    if (( waited >= GPU_RELEASE_TIMEOUT_SECONDS )); then
      printf 'GPUs did not return below the idle guard within %s seconds.\n' \
        "${GPU_RELEASE_TIMEOUT_SECONDS}" >&2
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

monitor_attempt() {
  local train_pid="$1"
  local telemetry_path="$2"
  local metrics_path="$3"
  local step_events_path="$4"
  local last_step=0
  local now_ns mem_available snapshot current_step

  printf 'unix_ns\tgpu\tused_mib\ttotal_mib\tutilization_pct\tmem_available_kib\n' \
    >"${telemetry_path}"
  printf 'unix_ns\tstep\n' >"${step_events_path}"
  while kill -0 "${train_pid}" 2>/dev/null; do
    now_ns="$(date +%s%N)"
    mem_available="$(
      awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo
    )"
    snapshot="$(gpu_snapshot 2>/dev/null || true)"
    while IFS=',' read -r gpu used total util; do
      gpu="${gpu//[[:space:]]/}"
      used="${used//[[:space:]]/}"
      total="${total//[[:space:]]/}"
      util="${util//[[:space:]]/}"
      if [[ -n "${SEEN_GPU_IDS[${gpu}]:-}" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
          "${now_ns}" "${gpu}" "${used}" "${total}" "${util}" \
          "${mem_available:-unknown}" >>"${telemetry_path}"
      fi
    done <<<"${snapshot}"

    if [[ -s "${metrics_path}" ]]; then
      current_step="$(
        awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ && $1 + 0 > max {max=$1+0}
          END {print max+0}' "${metrics_path}"
      )"
      while (( last_step < current_step )); do
        last_step=$((last_step + 1))
        printf '%s\t%s\n' "${now_ns}" "${last_step}" >>"${step_events_path}"
      done
    fi
    sleep "${MONITOR_INTERVAL_SECONDS}"
  done

  # Take a final sample and observe a final metrics flush.
  now_ns="$(date +%s%N)"
  mem_available="$(
    awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo
  )"
  snapshot="$(gpu_snapshot 2>/dev/null || true)"
  while IFS=',' read -r gpu used total util; do
    gpu="${gpu//[[:space:]]/}"
    used="${used//[[:space:]]/}"
    total="${total//[[:space:]]/}"
    util="${util//[[:space:]]/}"
    if [[ -n "${SEEN_GPU_IDS[${gpu}]:-}" ]]; then
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now_ns}" "${gpu}" "${used}" "${total}" "${util}" \
        "${mem_available:-unknown}" >>"${telemetry_path}"
    fi
  done <<<"${snapshot}"
  if [[ -s "${metrics_path}" ]]; then
    current_step="$(
      awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ && $1 + 0 > max {max=$1+0}
        END {print max+0}' "${metrics_path}"
    )"
    while (( last_step < current_step )); do
      last_step=$((last_step + 1))
      printf '%s\t%s\n' "${now_ns}" "${last_step}" >>"${step_events_path}"
    done
  fi
}

RESULTS_TSV="${ARTIFACT_ROOT}/probe_results.tsv"
printf '%s\n' \
  $'stage\tstage_ceiling\tprobe_max_frames\tattempt\tgradient_checkpointing\tactivation_checkpoint_offload\toffload_min_frames\texit_status\toptimizer_steps\telapsed_seconds\tstep2_interval_seconds\ttotal_global_frames\tstep2_global_frames\tend_to_end_frames_per_second\tstep2_frames_per_second\tpeak_used_mib_by_gpu\tworst_headroom_mib\tgate\treason\toutput_path\tlog_path\twarm_start_checkpoint\ttransition_loaded\tcheckpoint_lora_keys' \
  >"${RESULTS_TSV}"

ACTIVE_TRAIN_PID=""
ACTIVE_MONITOR_PID=""
stop_active_children() {
  if [[ -n "${ACTIVE_MONITOR_PID}" ]] \
    && kill -0 "${ACTIVE_MONITOR_PID}" 2>/dev/null; then
    kill "${ACTIVE_MONITOR_PID}" 2>/dev/null || true
  fi
  if [[ -n "${ACTIVE_TRAIN_PID}" ]] \
    && kill -0 "${ACTIVE_TRAIN_PID}" 2>/dev/null; then
    kill -TERM "${ACTIVE_TRAIN_PID}" 2>/dev/null || true
  fi
}
trap stop_active_children EXIT
trap 'stop_active_children; exit 130' INT
trap 'stop_active_children; exit 143' TERM

lora_key_count() {
  "${PYTHON}" -c \
    'from safetensors import safe_open
import sys
with safe_open(sys.argv[1], framework="pt", device="cpu") as handle:
    print(len(handle.keys()))' \
    "$1"
}

LAST_GATE=""
LAST_REASON=""
LAST_ATTEMPT=""
LAST_GC=""
LAST_OFFLOAD=""
LAST_CUTOFF=""
LAST_CHECKPOINT=""

run_attempt() {
  local stage="$1"
  local stage_ceiling="$2"
  local probe_max="$3"
  local metadata_path="$4"
  local attempt="$5"
  local gc="$6"
  local offload="$7"
  local cutoff="$8"
  local warm_start="$9"
  local attempt_id="${stage}_${attempt}"
  local attempt_root="${ARTIFACT_ROOT}/attempts/${attempt_id}"
  local output_path="${ARTIFACT_ROOT}/outputs/${attempt_id}"
  local log_path="${attempt_root}/train.log"
  local telemetry_path="${attempt_root}/gpu_telemetry.tsv"
  local step_events_path="${attempt_root}/step_events.tsv"
  local metrics_path="${output_path}/csv_log/metrics.csv"
  local start_s end_s elapsed status monitor_status
  local optimizer_steps=0
  local checkpoint_ok=0
  local checkpoint_lora_keys=0
  local transition_loaded="na"
  local oom=0
  local memory_stats peak_list worst_headroom
  local warm_start_lora_keys=""
  local total_frames step2_interval="na"
  local step2_global_frames="na"
  local end_to_end_fps="na"
  local step2_fps="na"
  local gate="fail"
  local reason="unknown"
  local -a train_extra_args=()

  mkdir -p "${attempt_root}"
  if [[ -e "${output_path}" ]]; then
    printf 'Refusing existing attempt output: %s\n' "${output_path}" >&2
    return 2
  fi
  if [[ -n "${warm_start}" ]]; then
    if [[ ! -s "${warm_start}" ]]; then
      printf 'Missing sequential warm-start checkpoint: %s\n' \
        "${warm_start}" >&2
      return 2
    fi
    if ! warm_start_lora_keys="$(lora_key_count "${warm_start}")" \
      || [[ "${warm_start_lora_keys}" != "800" ]]; then
      printf 'Warm-start checkpoint must contain exactly 800 LoRA keys: %s\n' \
        "${warm_start}" >&2
      return 2
    fi
    train_extra_args+=(--lora_checkpoint "${warm_start}")
  fi
  if ! check_gpu_idle "before ${attempt_id}"; then
    printf 'GPU idle guard failed before %s.\n' "${attempt_id}" >&2
    return 2
  fi

  total_frames="$(
    "${PYTHON}" -c \
      'import csv,sys; print(sum(int(r["num_frames"]) for r in csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8"))))' \
      "${metadata_path}"
  )"
  {
    printf 'stage=%s\n' "${stage}"
    printf 'stage_ceiling=%s\n' "${stage_ceiling}"
    printf 'probe_max_frames=%s\n' "${probe_max}"
    printf 'metadata_path=%s\n' "${metadata_path}"
    printf 'attempt=%s\n' "${attempt}"
    printf 'warm_start_checkpoint=%s\n' "${warm_start:-none}"
    printf 'gradient_checkpointing=%s\n' "${gc}"
    printf 'activation_checkpoint_offload=%s\n' "${offload}"
    printf 'offload_min_frames=%s\n' "${cutoff}"
  } >"${attempt_root}/config.txt"

  printf '[%s] starting %s: gc=%s offload=%s cutoff=%s\n' \
    "$(date -u +%FT%TZ)" "${attempt_id}" "${gc}" "${offload}" \
    "${cutoff:-none}" | tee -a "${log_path}"
  start_s="$(date +%s)"
  (
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    WAN_NOISE_STAGE="${WAN_NOISE_STAGE}" \
    DATASET_ROOT="${DATASET_ROOT}" \
    METADATA_PATH="${metadata_path}" \
    VALIDATION_METADATA_PATH="" \
    VALIDATION_STEPS="" \
    OUTPUT_PATH="${output_path}" \
    ACCELERATE_CONFIG="${ACCELERATE_CONFIG}" \
    HEIGHT=384 \
    WIDTH=512 \
    MAX_PIXELS=196608 \
    NUM_FRAMES=337 \
    LORA_RANK="${LORA_RANK}" \
    LORA_ALPHA="${LORA_ALPHA}" \
    LORA_DROPOUT=0.0 \
    LORA_TARGET_MODULES="q,k,v,o,ffn.0,ffn.2" \
    LEARNING_RATE="${LEARNING_RATE}" \
    WEIGHT_DECAY="${WEIGHT_DECAY}" \
    BATCH_SIZE=1 \
    GRADIENT_ACCUMULATION_STEPS=1 \
    NUM_EPOCHS=1 \
    DATASET_REPEAT=1 \
    TRAIN_SEED="${TRAIN_SEED}" \
    DATA_SEED="${DATA_SEED}" \
    FRAME_BUCKETED_SAMPLING=1 \
    DISABLE_INLINE_VALIDATION=1 \
    SAVE_STEPS=2 \
    SAVE_TRAINING_STATE=0 \
    SAVE_TRAINING_STATE_STEPS="" \
    RESUME_TRAINING_STATE="" \
    DATASET_NUM_WORKERS=0 \
    EXTRA_INPUTS=input_image \
    USE_GRADIENT_CHECKPOINTING="${gc}" \
    USE_GRADIENT_CHECKPOINTING_OFFLOAD="${offload}" \
    GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${cutoff}" \
    ENABLE_CSV_LOG=1 \
    ENABLE_TENSORBOARD_LOG=0 \
    ENABLE_SWANLAB_LOG=0 \
    ENABLE_WANDB_LOG=0 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    NCCL_NVLS_ENABLE=0 \
    bash "${TRAIN}" "${train_extra_args[@]}"
  ) >>"${log_path}" 2>&1 &
  ACTIVE_TRAIN_PID=$!
  monitor_attempt \
    "${ACTIVE_TRAIN_PID}" "${telemetry_path}" "${metrics_path}" \
    "${step_events_path}" &
  ACTIVE_MONITOR_PID=$!

  if wait "${ACTIVE_TRAIN_PID}"; then
    status=0
  else
    status=$?
  fi
  ACTIVE_TRAIN_PID=""
  if wait "${ACTIVE_MONITOR_PID}"; then
    monitor_status=0
  else
    monitor_status=$?
  fi
  ACTIVE_MONITOR_PID=""
  end_s="$(date +%s)"
  elapsed=$((end_s - start_s))

  if [[ -s "${metrics_path}" ]]; then
    optimizer_steps="$(
      awk -F, '$2 == "train/loss" && $1 ~ /^[0-9]+$/ {seen[$1]=1}
        END {for (step in seen) count++; print count+0}' "${metrics_path}"
    )"
  fi
  if [[ -s "${output_path}/step-2.safetensors" ]]; then
    if checkpoint_lora_keys="$(
      lora_key_count "${output_path}/step-2.safetensors"
    )" && [[ "${checkpoint_lora_keys}" == "800" ]]; then
      checkpoint_ok=1
    fi
  fi
  if [[ -n "${warm_start}" ]]; then
    transition_loaded=0
    if rg -q 'LoRA checkpoint loaded[.] Total 800 keys' "${log_path}"; then
      transition_loaded=1
    fi
  fi
  if rg -qi \
    'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory' \
    "${log_path}"; then
    oom=1
  fi

  memory_stats="$(
    awk -F'\t' -v selected="${CUDA_VISIBLE_DEVICES}" '
      BEGIN {
        count=split(selected, ids, ",")
        for (i=1; i<=count; i++) wanted[ids[i]]=1
      }
      NR > 1 && ($2 in wanted) && $3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/ {
        gpu=$2
        used=$3+0
        total[gpu]=$4+0
        samples[gpu]++
        if (!(gpu in peak) || used > peak[gpu]) peak[gpu]=used
      }
      END {
        valid=1
        worst=-1
        peaks=""
        for (i=1; i<=count; i++) {
          gpu=ids[i]
          if (!(gpu in samples)) {
            valid=0
            value="missing"
          } else {
            value=peak[gpu]
            headroom=total[gpu]-peak[gpu]
            if (worst < 0 || headroom < worst) worst=headroom
          }
          peaks=peaks (i == 1 ? "" : ",") gpu ":" value
        }
        printf "%s\t%s\t%s\n", valid, peaks, worst
      }' "${telemetry_path}"
  )"
  local memory_valid
  IFS=$'\t' read -r memory_valid peak_list worst_headroom <<<"${memory_stats}"

  if [[ -s "${step_events_path}" ]]; then
    step2_interval="$(
      "${PYTHON}" -c \
        'import csv,sys
rows=list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8"), delimiter="\t"))
times={int(r["step"]):int(r["unix_ns"]) for r in rows}
print(f"{(times[2]-times[1])/1e9:.6f}" if 1 in times and 2 in times else "na")' \
        "${step_events_path}"
    )"
  fi
  local ledger="${output_path}/epoch_sample_ledger_epoch_0000.json"
  if [[ -s "${ledger}" ]]; then
    step2_global_frames="$(
      "${PYTHON}" -c \
        'import json,sys
x=json.load(open(sys.argv[1], encoding="utf-8"))
samples=x.get("samples", [])
print(sum(int(row["num_frames"]) for row in samples[6:12]) if len(samples)==12 else "na")' \
        "${ledger}"
    )"
  fi
  if (( elapsed > 0 )); then
    end_to_end_fps="$(
      "${PYTHON}" -c \
        'import sys; print(f"{int(sys.argv[1])/float(sys.argv[2]):.6f}")' \
        "${total_frames}" "${elapsed}"
    )"
  fi
  if [[ "${step2_interval}" != "na" && "${step2_global_frames}" != "na" ]]; then
    step2_fps="$(
      "${PYTHON}" -c \
        'import sys; print(f"{int(sys.argv[1])/float(sys.argv[2]):.6f}")' \
        "${step2_global_frames}" "${step2_interval}"
    )"
  fi

  if (( monitor_status != 0 )); then
    reason="monitor_failed"
  elif (( status != 0 && oom == 1 )); then
    reason="oom"
  elif (( status != 0 )); then
    reason="runtime_error"
  elif [[ -n "${warm_start}" && "${transition_loaded}" != "1" ]]; then
    reason="transition_load_unverified"
  elif (( optimizer_steps != 2 || checkpoint_ok != 1 )); then
    reason="incomplete_two_step"
  elif [[ "${memory_valid}" != "1" ]]; then
    reason="missing_gpu_telemetry"
  elif (( worst_headroom < HEADROOM_GATE_MIB )); then
    reason="unsafe_headroom"
  else
    gate="pass"
    reason="accepted"
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${stage}" "${stage_ceiling}" "${probe_max}" "${attempt}" "${gc}" \
    "${offload}" "${cutoff:-none}" "${status}" "${optimizer_steps}" \
    "${elapsed}" "${step2_interval}" "${total_frames}" \
    "${step2_global_frames}" "${end_to_end_fps}" "${step2_fps}" \
    "${peak_list}" "${worst_headroom}" "${gate}" "${reason}" \
    "${output_path}" "${log_path}" "${warm_start:-none}" \
    "${transition_loaded}" "${checkpoint_lora_keys}" >>"${RESULTS_TSV}"

  printf '[%s] finished %s: gate=%s reason=%s steps=%s worst_headroom=%s MiB\n' \
    "$(date -u +%FT%TZ)" "${attempt_id}" "${gate}" "${reason}" \
    "${optimizer_steps}" "${worst_headroom}"

  LAST_GATE="${gate}"
  LAST_REASON="${reason}"
  LAST_ATTEMPT="${attempt}"
  LAST_GC="${gc}"
  LAST_OFFLOAD="${offload}"
  LAST_CUTOFF="${cutoff}"
  LAST_CHECKPOINT="${output_path}/step-2.safetensors"

  if ! wait_for_gpu_release; then
    return 2
  fi
}

record_monotonic_skip() {
  local stage="$1"
  local stage_ceiling="$2"
  local probe_max="$3"
  local attempt="$4"
  local gc="$5"
  local offload="$6"
  local cutoff="$7"
  local reason="$8"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\tna\t0\t0\tna\tna\tna\tna\tna\tna\tna\tskipped\t%s\tna\tna\tna\tna\tna\n' \
    "${stage}" "${stage_ceiling}" "${probe_max}" "${attempt}" "${gc}" \
    "${offload}" "${cutoff:-none}" "${reason}" >>"${RESULTS_TSV}"
}

declare -A SELECTED_GC=()
declare -A SELECTED_OFFLOAD=()
declare -A SELECTED_CUTOFF=()
declare -A SELECTED_ATTEMPT=()
declare -A SELECTED_CHECKPOINT=()
NO_GC_UNSAFE=0
GC_NO_OFFLOAD_UNSAFE=0

select_stage_policy() {
  local stage="$1"
  local stage_ceiling="$2"
  local probe_max="$3"
  local metadata_path="$4"
  local warm_start="$5"
  shift 5
  local candidate attempt gc offload cutoff
  local selected=0

  for candidate in "$@"; do
    IFS=: read -r attempt gc offload cutoff <<<"${candidate}"
    if [[ "${gc}" == "0" && "${NO_GC_UNSAFE}" == "1" ]]; then
      record_monotonic_skip \
        "${stage}" "${stage_ceiling}" "${probe_max}" "${attempt}" \
        "${gc}" "${offload}" "${cutoff}" \
        "shorter_no_gc_configuration_failed"
      continue
    fi
    if [[ "${gc}" == "1" && "${offload}" == "0" \
      && "${GC_NO_OFFLOAD_UNSAFE}" == "1" ]]; then
      record_monotonic_skip \
        "${stage}" "${stage_ceiling}" "${probe_max}" "${attempt}" \
        "${gc}" "${offload}" "${cutoff}" \
        "shorter_gc_no_offload_configuration_failed"
      continue
    fi

    if ! run_attempt \
      "${stage}" "${stage_ceiling}" "${probe_max}" "${metadata_path}" \
      "${attempt}" "${gc}" "${offload}" "${cutoff}" "${warm_start}"; then
      printf '%s/%s could not complete its guarded probe lifecycle.\n' \
        "${stage}" "${attempt}" >&2
      return 1
    fi
    if [[ "${LAST_GATE}" == "pass" ]]; then
      SELECTED_GC["${stage}"]="${LAST_GC}"
      SELECTED_OFFLOAD["${stage}"]="${LAST_OFFLOAD}"
      SELECTED_CUTOFF["${stage}"]="${LAST_CUTOFF}"
      SELECTED_ATTEMPT["${stage}"]="${LAST_ATTEMPT}"
      SELECTED_CHECKPOINT["${stage}"]="${LAST_CHECKPOINT}"
      selected=1
      break
    fi
    if [[ "${LAST_REASON}" == "runtime_error" \
      || "${LAST_REASON}" == "monitor_failed" \
      || "${LAST_REASON}" == "missing_gpu_telemetry" \
      || "${LAST_REASON}" == "transition_load_unverified" \
      || "${LAST_REASON}" == "incomplete_two_step" ]]; then
      printf '%s/%s failed for a non-memory reason; refusing fallback.\n' \
        "${stage}" "${attempt}" >&2
      return 1
    fi
    if [[ "${gc}" == "0" ]]; then
      NO_GC_UNSAFE=1
    elif [[ "${offload}" == "0" ]]; then
      GC_NO_OFFLOAD_UNSAFE=1
    fi
  done

  if (( selected != 1 )); then
    printf 'No configuration passed the %s headroom gate for %s.\n' \
      "${HEADROOM_GATE_MIB}" "${stage}" >&2
    return 1
  fi
}

PROBE_STATUS="pass"
if ! select_stage_policy \
  stage1 121 121 "${PROBE_121}" "" \
  "no_gc:0:0:" "gc:1:0:" "gc_offload:1:1:121"; then
  PROBE_STATUS="fail"
fi
if [[ "${PROBE_STATUS}" == "pass" ]] \
  && ! select_stage_policy \
    stage2 161 161 "${PROBE_161}" "${SELECTED_CHECKPOINT[stage1]}" \
    "no_gc:0:0:" "gc:1:0:" "gc_offload:1:1:161"; then
  PROBE_STATUS="fail"
fi
if [[ "${PROBE_STATUS}" == "pass" ]] \
  && ! select_stage_policy \
    stage3 337 333 "${PROBE_333}" "${SELECTED_CHECKPOINT[stage2]}" \
    "gc:1:0:" "gc_offload:1:1:297"; then
  PROBE_STATUS="fail"
fi

SELECTED_CONFIG="${ARTIFACT_ROOT}/selected_config.env"
{
  printf 'CURRICULUM_MEMORY_PROBE_STATUS=%q\n' "${PROBE_STATUS}"
  printf 'CURRICULUM_MEMORY_HEADROOM_GATE_MIB=%q\n' "${HEADROOM_GATE_MIB}"
  printf 'CURRICULUM_MEMORY_PROBE_RESULTS=%q\n' "${RESULTS_TSV}"
  printf 'RUN_NOISE_STAGES=%q\n' "high low"
  printf 'RUN_CURRICULUM_STAGES=%q\n' "121 161 337"
  for stage_number in 1 2 3; do
    stage="stage${stage_number}"
    printf 'STAGE%s_USE_GRADIENT_CHECKPOINTING=%q\n' \
      "${stage_number}" "${SELECTED_GC[${stage}]:-}"
    printf 'STAGE%s_USE_GRADIENT_CHECKPOINTING_OFFLOAD=%q\n' \
      "${stage_number}" "${SELECTED_OFFLOAD[${stage}]:-}"
    printf 'STAGE%s_GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES=%q\n' \
      "${stage_number}" "${SELECTED_CUTOFF[${stage}]:-}"
    printf 'STAGE%s_MEMORY_PROBE_ATTEMPT=%q\n' \
      "${stage_number}" "${SELECTED_ATTEMPT[${stage}]:-}"
  done
} >"${SELECTED_CONFIG}"

printf 'probe_status=%s\nresults=%s\nselected_config=%s\n' \
  "${PROBE_STATUS}" "${RESULTS_TSV}" "${SELECTED_CONFIG}"
if [[ "${PROBE_STATUS}" != "pass" ]]; then
  exit 1
fi
