#!/usr/bin/env bash

if [[ -z "${REPO_ROOT:-}" ]]; then
  BIOLAB_PROFILE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${BIOLAB_PROFILE_DIR}/../../.." && pwd)"
fi

biolab_detect_profile() {
  if [[ -n "${BIOLAB_SERVER_PROFILE:-}" && "${BIOLAB_SERVER_PROFILE}" != "auto" ]]; then
    printf "%s\n" "${BIOLAB_SERVER_PROFILE}"
  elif [[ -d /workspace/shilong/data || -n "${RUNPOD_POD_ID:-}" ]]; then
    printf "runpod\n"
  else
    printf "slurm\n"
  fi
}

BIOLAB_SERVER_PROFILE="$(biolab_detect_profile)"
export BIOLAB_SERVER_PROFILE

biolab_default_env_manager() {
  case "${BIOLAB_SERVER_PROFILE}" in
    runpod) printf "uv\n" ;;
    *) printf "conda\n" ;;
  esac
}

BIOLAB_ENV_MANAGER="${BIOLAB_ENV_MANAGER:-$(biolab_default_env_manager)}"
export BIOLAB_ENV_MANAGER

biolab_default_env_prefix() {
  case "${BIOLAB_ENV_MANAGER}" in
    uv) printf "%s\n" "${REPO_ROOT}/.venv-biolab-wan" ;;
    conda) printf "%s\n" "${REPO_ROOT}/.conda/envs/diffsynth-biolab-wan" ;;
    *)
      echo "Unsupported BIOLAB_ENV_MANAGER=${BIOLAB_ENV_MANAGER}; expected uv or conda." >&2
      return 1
      ;;
  esac
}

ENV_PREFIX="${ENV_PREFIX:-$(biolab_default_env_prefix)}"
export ENV_PREFIX

biolab_default_finebio_root() {
  case "${BIOLAB_SERVER_PROFILE}" in
    runpod) printf "/workspace/shilong/data/finebio\n" ;;
    *) printf "/scratch/gpfs/MENGDIW/yl5928/LabOS/finebio\n" ;;
  esac
}

biolab_default_lsv_root() {
  case "${BIOLAB_SERVER_PROFILE}" in
    runpod) printf "/workspace/shilong/data/cong-lab__lsv\n" ;;
    *) printf "/scratch/gpfs/MENGDIW/yl5928/LabOS/LSV_slim/LSV\n" ;;
  esac
}

biolab_last_gpu() {
  local last_gpu
  if command -v nvidia-smi >/dev/null 2>&1; then
    last_gpu="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | awk 'NF {gsub(/ /, ""); last=$1} END {print last}')"
    if [[ -n "${last_gpu}" ]]; then
      printf "%s\n" "${last_gpu}"
      return 0
    fi
  fi
  printf "5\n"
}

biolab_export_runpod_cuda_default() {
  if [[ "${BIOLAB_SERVER_PROFILE}" == "runpod" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${BIOLAB_DEFAULT_CUDA_VISIBLE_DEVICES:-$(biolab_last_gpu)}"
  fi
}

biolab_activate_env() {
  case "${BIOLAB_ENV_MANAGER}" in
    uv)
      if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
        echo "Missing uv environment at ${ENV_PREFIX}; run examples/wanvideo/biolab_lora/setup_env.sh first." >&2
        return 1
      fi
      # shellcheck disable=SC1091
      source "${ENV_PREFIX}/bin/activate"
      BIOLAB_PYTHON="${ENV_PREFIX}/bin/python"
      ;;
    conda)
      if ! command -v conda >/dev/null 2>&1; then
        echo "conda was not found on PATH. Source your conda init script or set BIOLAB_ENV_MANAGER=uv." >&2
        return 1
      fi
      eval "$(conda shell.bash hook)"
      conda activate "${ENV_PREFIX}"
      BIOLAB_PYTHON="$(command -v python)"
      ;;
    *)
      echo "Unsupported BIOLAB_ENV_MANAGER=${BIOLAB_ENV_MANAGER}; expected uv or conda." >&2
      return 1
      ;;
  esac
  export BIOLAB_PYTHON
}
