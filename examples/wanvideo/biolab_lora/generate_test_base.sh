#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

exec "${REPO_ROOT}/examples/wanvideo/biolab_lora/generate_test_comparison.sh" \
  --variants base \
  --source-datasets finebio,lsv \
  --samples-per-source 10 \
  "$@"
